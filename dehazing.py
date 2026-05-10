from collections import namedtuple
import torch.cuda
from cv2.ximgproc import guidedFilter
from utils.imresize import np_imresize
from utils.image_io import *
from utils.file_io import write_log, write_process
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from options import options
from net.DehazeNet import *
from utils.DCP import *
from clip import *
from ResNet import *
from prompts import *
from clip_loss import *
from skimage.color import rgb2hsv
from utils.util import *

#随机种子设置
# def seed_torch(seed=424):
#      random.seed(seed)
#      os.environ['PYTHONHASHSEED'] = str(seed) # 为了禁止hash随机化，使得实验可复现
#      np.random.seed(seed)
#      torch.manual_seed(seed)
#      torch.cuda.manual_seed(seed)
#      torch.cuda.manual_seed_all(seed) # if you are using multi-GPU.
#      torch.backends.cudnn.benchmark = False
#      torch.backends.cudnn.deterministic = True
#
# seed_torch()

DehazeResult_psnr = namedtuple("DehazeResult", ['learned', 't', 'a', 'psnr'])
DehazeResult_ssim = namedtuple("DehazeResult", ['learned', 't', 'a', 'ssim'])

DehazeResult_psnr_j = namedtuple("DehazeResult", ['learned', 't', 'a', 'psnr'])
DehazeResult_ssim_j = namedtuple("DehazeResult", ['learned', 't', 'a', 'ssim'])

class Dehaze(object):

    def __init__(self, image_name, image, gt_img, opt):
        self.best_result_ssim_j = None
        self.best_result_j = None
        self.image_name = image_name
        self.image = image
        self.gt_img = gt_img
        self.num_iter = opt.num_iter
        self.ambient_val = None
        self.mse_loss = None
        self.learning_rate = opt.learning_rate
        self.parameters = None
        self.current_result_psnr = None
        self.output_path = "output/" + opt.datasets + '/' + opt.name + '/'
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.data_type = torch.cuda.FloatTensor
        self.clip = opt.clip
        self.best_result = None
        self.best_result_ssim = None
        self.image_out = None
        self.mask_out = None
        self.total_loss = None
        self._init_all()

    def _init_images(self):
        self.original_image = self.image.copy()
        self.image_torch = np_to_torch(self.image).type(self.data_type)

    def _init_nets(self):

        self.dehazeNet = DehazeNet().type(self.data_type)

        self.encoder_model = ModifiedResNet([3, 4, 6, 3]).to(self.device)

        self.encoder_model.load_pretrain_model('./clip_model/RN50.pt',self.device)

        for param in self.encoder_model.parameters():
            param.requires_grad = False

        self.clip_model, _ = clip.load("RN50", device=self.device, download_root="./clip_model/")

        for param in self.clip_model.parameters():
            param.requires_grad = False

    def _init_ambient(self):

        atmosphere = get_atmosphere(self.image)
        self.ambient_val = nn.Parameter(data=torch.cuda.FloatTensor(atmosphere.reshape((1, 3, 1, 1))),
                                        requires_grad=False)

    def _init_parameters(self):

        parameters = [p for p in self.dehazeNet.parameters()]
        self.parameters = parameters

    def _init_loss(self):

        self.mse_loss = torch.nn.MSELoss().type(self.data_type)
        self.cr_loss = LossNetwork()

    def _init_inputs(self):

        self.out  = self.encoder_model(self.image_torch)

        self.prompt = initial_prompt(1,10)

        enhance_text = ['Extract clear image features of scale 1/16.', 'Extract clear image features of scale 1/8.',
                        'Extract clear image features of scale 1/4.', 'Extract clear image features of scale 1/4.', ]
        text = clip.tokenize(enhance_text).to(self.device)

        self.text = self.clip_model.encode_text(text).type(self.data_type)

    def _init_all(self):
        self._init_images()
        self._init_nets()
        self._init_ambient()
        self._init_inputs()
        self._init_parameters()
        self._init_loss()

    def optimize(self):
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = True

        optimizer = torch.optim.Adam(self.parameters, lr=self.learning_rate)
        for j in range(self.num_iter):
            optimizer.zero_grad()
            self._optimization_closure(j)
            self._obtain_current_result(j)
            self._plot_closure(j)
            optimizer.step()

    def _optimization_closure(self,step):

        self.image_out, self.mask_out = self.dehazeNet(self.out, self.text)

        self.haze_out = self.mask_out * self.image_out + (1 - self.mask_out) * self.ambient_val

        self.asm = (self.image_torch - self.ambient_val) / self.mask_out + self.ambient_val

        hsv = np_to_torch(rgb2hsv(torch_to_np(self.image_out).transpose(1, 2, 0)))
        cap_prior = hsv[:, :, :, 2] - hsv[:, :, :, 1]
        self.cap_loss = self.mse_loss(cap_prior, torch.zeros_like(cap_prior))

        self.mseloss = self.mse_loss(self.mask_out * self.image_out + (1 - self.mask_out) * self.ambient_val,
                                     self.image_torch)

        ran_j = img_resize(self.image_out)
        ran_asm = img_resize(self.asm)
        ran_input = img_resize(self.image_torch)

        self.prompt = TextChoice(self.clip_model, ran_j, ran_asm, ran_input,self.prompt,1,10, step)

        self.cr = self.cr_loss(ran_j, self.prompt, 1,10, self.clip_model)

        self.total_loss = self.mseloss + self.cap_loss + self.cr

        self.total_loss.backward(retain_graph=True)

    def _obtain_current_result(self, step):
        if step % 5 == 0:
            image_out_np = np.clip(torch_to_np(self.image_out), 0, 1)
            mask_out_np = np.clip(torch_to_np(self.mask_out), 0, 1)
            ambient_out_np = np.clip(torch_to_np(self.ambient_val), 0, 1)
            mask_out_np = self.t_matting(mask_out_np)

            post = np.clip((self.image - ((1 - mask_out_np) * ambient_out_np)) / mask_out_np, 0, 1)

            psnr = peak_signal_noise_ratio(self.gt_img, post)

            psnr_j = peak_signal_noise_ratio(self.gt_img,image_out_np)

            ssim = structural_similarity(self.gt_img.transpose(1, 2, 0), post.transpose(1, 2, 0), multichannel=True)

            ssim_j = structural_similarity(self.gt_img.transpose(1, 2, 0), image_out_np.transpose(1, 2, 0), multichannel=True)

            self.current_result_psnr = DehazeResult_psnr(learned=image_out_np, t=mask_out_np, a=ambient_out_np,
                                                         psnr=psnr)

            self.current_result_ssim = DehazeResult_ssim(learned=image_out_np, t=mask_out_np, a=ambient_out_np,
                                                         ssim=ssim)

            self.current_result_psnr_j = DehazeResult_psnr(learned=image_out_np, t=mask_out_np, a=ambient_out_np,
                                                         psnr=psnr_j)

            self.current_result_ssim_j = DehazeResult_ssim(learned=image_out_np, t=mask_out_np, a=ambient_out_np,
                                                         ssim=ssim_j)

            if self.best_result is None or self.best_result.psnr < self.current_result_psnr.psnr:
                self.best_result = self.current_result_psnr

            if self.best_result_ssim is None or self.best_result_ssim.ssim < self.current_result_ssim.ssim:
                self.best_result_ssim = self.current_result_ssim

            if self.best_result_j is None or self.best_result_j.psnr < self.current_result_psnr_j.psnr:
                self.best_result_j = self.current_result_psnr_j

            if self.best_result_ssim_j is None or self.best_result_ssim_j.ssim < self.current_result_ssim_j.ssim:
                self.best_result_ssim_j = self.current_result_ssim_j


    def _plot_closure(self, step):
        print('Iteration %05d    Loss  %f %f %0.4f%% cur_ssim %f max_ssim: %f cur_psnr %f max_psnr %f max_psnr_j %f max_ssim_j %f \n' % (
            step, self.total_loss.item(),
            self.cr,
            # self.cr_loss_value,
            self.cr / self.total_loss.item(),
            self.current_result_ssim.ssim,
            self.best_result_ssim.ssim,
            self.current_result_psnr.psnr,
            self.best_result.psnr,
            self.best_result_j.psnr,
            self.best_result_ssim_j.ssim,), '\r', end='',flush=True)

        write_process('./log/process.txt','Iteration %05d    Loss  %f %f %0.4f%% cur_ssim %f max_ssim: %f cur_psnr %f max_psnr %f\n' % (
            step, self.total_loss.item(),
            self.cr,
            # self.cr_loss_value,
            self.cr / self.total_loss.item(),
            self.current_result_ssim.ssim,
            self.best_result_ssim.ssim,
            self.current_result_psnr.psnr,
            self.best_result.psnr))

    def finalize(self):
        psnr_a = np_imresize(self.best_result.a, output_shape=self.image.shape[1:])
        psnr_t = np_imresize(self.best_result.t, output_shape=self.image.shape[1:])
        psnr_j = np_imresize(self.best_result_j.learned, output_shape=self.image.shape[1:])
        psnr_img = np.clip((self.image - ((1 - psnr_t) * psnr_a)) / psnr_t, 0, 1)
        save_image(self.image_name + "_PSNR_J", psnr_j, self.output_path)
        save_image(self.image_name + "_PSNR", psnr_img, self.output_path)
        ssim_a = np_imresize(self.best_result_ssim.a, output_shape=self.image.shape[1:])
        ssim_t = np_imresize(self.best_result_ssim.t, output_shape=self.image.shape[1:])
        ssim_j = np_imresize(self.best_result_ssim_j.learned, output_shape=self.image.shape[1:])
        ssim_img = np.clip((self.image - ((1 - ssim_t) * ssim_a)) / ssim_t, 0, 1)
        save_image(self.image_name + "_SSIM_J", ssim_j, self.output_path)
        save_image(self.image_name + "_SSIM", ssim_img, self.output_path)

    def t_matting(self, mask_out_np):
        refine_t = guidedFilter(self.image.transpose(1, 2, 0).astype(np.float32),
                                mask_out_np[0].astype(np.float32), 50, 1e-4)
        if self.clip:
            return np.array([np.clip(refine_t, 0.1, 1)])
        else:
            return np.array([np.clip(refine_t, 0, 1)])


def dehazing(opt):
    torch.cuda.set_device(opt.cuda)

    file_name = 'log/' + opt.datasets + '_' + opt.name + '.txt'

    if opt.datasets == 'SOTS_indoor':
        hazy_add = 'data/' + opt.datasets + '/synthetic/*.png'
        img_num = 500
    elif opt.datasets == 'SOTS_outdoor':
        hazy_add = 'data/' + opt.datasets + '/synthetic/*.jpg'
        img_num = 500
    elif opt.datasets == 'HSTS':
        hazy_add = 'data/' + opt.datasets + '/synthetic/*.jpg'
        img_num = 10
    elif opt.datasets == 'NTIRE20':
        hazy_add = 'data/' + opt.datasets + '/haze/*.png'
        img_num = 5
    elif opt.datasets == 'SateHaze_thin':
        hazy_add = 'data/SateHaze/test_thin/input/*.png'
        img_num = 45
    elif opt.datasets == 'SateHaze_moderate':
        hazy_add = 'data/SateHaze/test_moderate/input/*.png'
        img_num = 45
    elif opt.datasets == 'SateHaze_thick':
        hazy_add = 'data/SateHaze/test_thick/input/*.png'
        img_num = 45
    else:
        print('There are no proper datasets')
        return

    print(hazy_add, img_num)

    rec_psnr = 0
    rec_ssim = 0
    j_psnr = 0
    j_ssim = 0

    for item in sorted(glob.glob(hazy_add)):
        print(item)
        if opt.datasets == 'HSTS' or opt.datasets == 'SOTS_outdoor':
            name = item.split('.')[0].split('/')[3]
        elif opt.datasets == 'SOTS_indoor':
            name = item.split('.')[0].split('/')[3]
        elif opt.datasets == 'real-world':
            name = item.split('.')[0].split('/')[2]
        elif opt.datasets == 'NTIRE20':
            name = item.split('.')[0].split('/')[3]
        elif opt.datasets == 'SateHaze_thin':
            name = item.split('.')[0].split('/')[4]
        elif opt.datasets == 'SateHaze_moderate':
            name = item.split('.')[0].split('/')[4]
        elif opt.datasets == 'SateHaze_thick':
            name = item.split('.')[0].split('/')[4]

        print(name)

        if opt.datasets == 'SOTS_indoor':
            gt_add = 'data/' + opt.datasets + '/original/' + name.split('_')[0] + '.png'
        elif opt.datasets == 'SOTS_outdoor':
            gt_add = 'data/' + opt.datasets + '/original/' + name + '.jpg'
        elif opt.datasets == 'HSTS':
            gt_add = 'data/' + opt.datasets + '/original/' + name + '.jpg'
        elif opt.datasets == 'NTIRE20':
            gt_add = 'data/' + opt.datasets + '/gt/' + name + '.png'
        elif opt.datasets == 'SateHaze_thin':
            gt_add = 'data/SateHaze/test_thin/target/' + name + '.png'
        elif opt.datasets == 'SateHaze_moderate':
            gt_add = 'data/SateHaze/test_moderate/target/' + name + '.png'
        elif opt.datasets == 'SateHaze_thick':
            gt_add = 'data/SateHaze/test_thick/target/' + name + '.png'

        hazy_img = prepare_image(item)
        gt_img = prepare_gt(gt_add, dataset=opt.datasets)

        dh = Dehaze(name, hazy_img, gt_img, opt)
        dh.optimize()
        dh.finalize()
        psnr_rec = dh.best_result.psnr
        ssim_rec = dh.best_result_ssim.ssim
        psnr_j = dh.best_result_j.psnr
        ssim_j = dh.best_result_ssim_j.ssim
        write_log(file_name, name, psnr_rec, ssim_rec,psnr_j,ssim_j)
        rec_psnr += psnr_rec
        rec_ssim += ssim_rec
        j_psnr += psnr_j
        j_ssim += ssim_j

    rec_psnr = rec_psnr / img_num
    rec_ssim = rec_ssim / img_num
    j_psnr = j_psnr / img_num
    j_ssim = j_ssim / img_num
    write_log(file_name, 'Average', rec_psnr, rec_ssim,j_psnr,j_ssim)


if __name__ == "__main__":
    dehazing(options)
    print('Zero-Shot Image Dehaze Done. Good Luck!')
