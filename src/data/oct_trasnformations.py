from typing import List
import torch
import torch.nn as nn
import numpy as np
from monai.transforms import RandomizableTransform
import cv2
from pathlib import Path
import matplotlib.pyplot as plt
import torch.nn.functional as F
import albumentations as A
from torchvision.transforms import CenterCrop, RandomAffine, InterpolationMode
from torchvision.transforms.functional import adjust_brightness, adjust_contrast, adjust_sharpness, adjust_gamma, resize
from kornia.enhance import equalize_clahe
from kornia.filters import median_blur, unsharp_mask

class BatchWrapper(nn.Module):
    """Kornia adaptation class: Wraps a transform to ensure it always gets a 4D tensor and returns a 3D tensor."""
    def __init__(self, transform):
        super().__init__()
        self.transform = transform

    def forward(self, img):
        is_3d = img.ndim == 3
        if is_3d:
            img = img.unsqueeze(0)
        
        res = self.transform(img)
        
        if is_3d:
            res = res.squeeze(0)
        return res
    
class RandomFFTFilter(RandomizableTransform):
    """
    A MONAI transform that applies FFT filtering with random frequency cutoff.
    
    This transform:
    1. Applies FFT to the input tensor
    2. Removes frequency components based on a randomly chosen cutoff value k
    3. Applies inverse FFT to reconstruct the image
    
    Args:
        keys: Keys of the corresponding items to be transformed.
        p_remove_range: Range of frequency cutoff values to sample from (default: (0.05, 0.3))
        allow_missing_keys: Whether to silently skip missing keys (default: False)
    """
    
    def __init__(self, p_remove_range: List[float], prob: float = 1.0):
        RandomizableTransform.__init__(self, prob=prob)

        self.p_remove_range = p_remove_range # percentage of amplitude information that is removed
        assert 0 <= self.p_remove_range[0] <= self.p_remove_range[1] <= 0.7, "Invalid p_remove range"
        # maximum value is 0.7, as the inverse fft will not be able to reconstruct the image
        self.p_remove = None

    def randomize(self, data=None) -> None:
        """
        Randomly choose a value for k within the specified range.
        """
        self._do_transform = self.R.random() < self.prob
        self.p_remove = self.R.uniform(self.p_remove_range[0], self.p_remove_range[1])

    def fft_apply(self, img: torch.Tensor) -> torch.Tensor:
        """
        Apply FFT to the input tensor.
        """
        if not isinstance(img, torch.Tensor):
            img = torch.tensor(img, dtype=torch.float32)

        img = torch.fft.rfft2(img)
        img = torch.fft.fftshift(img)
        return img

    def inverse(self, data):
        """
        Apply inverse FFT to the input tensor.
        """
        if not isinstance(data, torch.Tensor):
            data = torch.tensor(data, dtype=torch.float32)

        # shift back
        data = torch.fft.ifftshift(data)
        data = torch.fft.irfft2(data)
        return data
    
    def compute_circular_mask(self, h, w, center=None, radius=None):
        """
        Compute a circular mask for the given image dimensions.
        
        Args:
            h: Height of the image"
            w: Width of the image"
            center: Center of the circle as (x, y) (default: (w/2, h/2))
            radius: Radius of the circle (default: min(w, h)/2)"
        """
        if center is None:
            center = (int(w/2), int(h/2))
        if radius is None:
            radius = torch.min(center[0], center[1], w-center[0], h-center[1])
        
        Y, X = torch.arange(w).unsqueeze(0), torch.arange(h).unsqueeze(1)
        dist_from_center = torch.sqrt((X - center[1])**2 + (Y-center[0])**2)

        mask = dist_from_center <= radius
        return mask
        
    def _apply_fft_filter(self, img: torch.Tensor) -> torch.Tensor:

        if not isinstance(img, torch.Tensor):
            img = torch.tensor(img, dtype=torch.float32)

        fft_img = self.fft_apply(img)

        h, w = fft_img.shape[-2], fft_img.shape[-1]

        # k is percentage of amplitude information that is removed
        mask = self.compute_circular_mask(h, w, radius=int(min(h, w) * self.p_remove)) 
        fft_img[..., ~mask] = 0

        return torch.abs(self.inverse(fft_img))
    def __call__(self, data):
        self.randomize()
        if self._do_transform:
            data = self._apply_fft_filter(data)
        return data


class RemoveRegistrationArtifacts(nn.Module):

    def __init__(self, threshold=254, dilation_kernel_size=7, dilation_iterations=2):
        super().__init__()

        self.threshold = threshold
        self.dilation_kernel_size = dilation_kernel_size
        self.dilation_iterations = dilation_iterations

    def forward(self, img):

        if isinstance(img, torch.Tensor):
            img = img.squeeze().cpu().numpy()

        # Ensure the image is a NumPy array
        if not isinstance(img, np.ndarray):
            raise ValueError("Input image must be a NumPy array but is of type {}".format(type(img)))

        # figure out which pixels are white
        _, mask = cv2.threshold(img, self.threshold, 255, cv2.THRESH_BINARY)

        # find contours (white regions) in the mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # if no contours are found, return the original image
        if len(contours) == 0:
            return img

        # find contours that touch the border of the image
        border_contours = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if x == 0 or y == 0 or x + w == mask.shape[1] or y + h == mask.shape[0]:
                border_contours.append(contour)

        largest_mask = np.zeros_like(mask)
        for contour in border_contours:
            cv2.drawContours(largest_mask, [contour], -1, 255, thickness=cv2.FILLED)

        # apply dilation to fill small gaps between contours
        kernel = np.ones((self.dilation_kernel_size, self.dilation_kernel_size), np.uint8)
        largest_mask_dilated = cv2.dilate(largest_mask, kernel, iterations=self.dilation_iterations)

        # invert the mask to get the area outside the two largest white regions
        content_mask = cv2.bitwise_not(largest_mask_dilated)

        result = cv2.bitwise_and(img, img, mask=content_mask)

        # Convert back to torch tensor if necessary
        if isinstance(img, torch.Tensor):
            result = torch.from_numpy(result).float()

        return result
    

class FewShotMixUp(RandomizableTransform):
    """
    An augmentation that performs the MixUp operation in the paper "Mixup: Beyond Empirical Risk Minimization" by Zhang et al.
    The MixUp operation is defined as follows:
    Given two images x1 and x2, and the mixup parameter alpha, the mixed image x' is defined as:
    x' = alpha * x1 + (1 - alpha) * x2

    """
    def __init__(self, 
                 target_img_folder: str = 'data/few_shot_targets', 
                 prob: float = 0.3, 
                 mixup_alpha_range: list = [0.7, 1.0], 
                 mixup_methods: list = ['fft', 'svdna', 'linear'], 
                 mixup_probs: list = [0.3, 0.3, 0.4]):
        
        super().__init__()
        self.target_img_folder = Path(target_img_folder)
        self.target_svd_folder = self.target_img_folder / 'SVD'

        self.prob = prob
        self.mixup_alpha_range = mixup_alpha_range
        self.mixup_methods = mixup_methods
        self.mixup_probs = mixup_probs

        assert len(mixup_methods) == len(mixup_probs)
        assert sum(mixup_probs) == 1, 'Mixup probs must sum to 1'

        self.do_augment = False
        self.mixup_method = None
        self.alpha = None
        self._k = None

        self._save_target_svds()
        self.target_imgs = list(self.target_img_folder.glob('*.npz'))
        self.target_svds = list(self.target_svd_folder.glob('*.npz'))

    def _save_target_svds(self):

        if not self.target_svd_folder.exists():
            self.target_svd_folder.mkdir(exist_ok=True)
            
            folder = Path(self.target_img_folder)

            img_files = list(folder.glob('*.npz'))
            for img_file in img_files:
                img = np.load(img_file)['img']
                U, S, V = np.linalg.svd(img, full_matrices=False)
                np.savez(self.target_svd_folder / img_file.name, U=U, S=S, V=V)

    def sample_target_img(self):
        img_file = self.R.choice(self.target_imgs)
        img = torch.from_numpy(np.load(img_file)['img'])
        return img
    
    def sample_target_svd(self):
        svd_file = self.R.choice(self.target_svds)
        svd = np.load(svd_file)
        svd = {k: torch.from_numpy(svd[k]) for k in svd.files}
        return svd['U'], svd['S'], svd['V']

    def randomize(self):
        self.do_augment = self.R.random() < self.prob
        self.mixup_method = self.R.choice(self.mixup_methods, p=self.mixup_probs)
        self.alpha = self.R.uniform(*self.mixup_alpha_range) # mixup parameter for how much of the target image to mix in
        self._k = int(self.R.uniform(30, 50)) # SVDNA parameter for how many singular values to transfer

    def mixup(self, img1, img2, alpha):
        return alpha * img1 + (1 - alpha) * img2
    
    def fft_mixup(self, source_img, target_img):
        source_img_fft = torch.fft.fftn(source_img, dim=[-2, -1])
        target_img_fft = torch.fft.fftn(target_img, dim=[-2, -1])

        source_img_fft = self.mixup(source_img_fft, target_img_fft, self.alpha)
        source_img = torch.fft.ifftn(source_img_fft, dim=[-2, -1])

        return torch.abs(source_img)
    
    def svdna_mixup(self, source_img, target_decomp):

        U_t, S_t, V_t = target_decomp
        U_s, S_s, V_s = torch.linalg.svd(source_img, full_matrices=False)

        # remove _k first singular values from target; remove _k last singular values from source
        S_t[:self._k] = 0
        S_s[self._k:] = 0

        # put them back together
        target_style = torch.matmul(U_t, torch.matmul(torch.diag(S_t), V_t))
        source_content = torch.matmul(U_s, torch.matmul(torch.diag(S_s), V_s))

        source_content, target_style = self._match_size(source_content, target_style)

        # add them according to alpha
        noise_adapted_source = self.mixup(source_content, target_style, self.alpha)#.clip(0, 1)
        # normalize to [0, 1], do not clip
        noise_adapted_source = (noise_adapted_source - noise_adapted_source.min()) / (noise_adapted_source.max() - noise_adapted_source.min())

        # the original SVDNA way
        #source_img = (source_content + target_style).clip(0, 1)

        return noise_adapted_source
    
    def _match_size(self, source_img, target_img):
        if isinstance(target_img, np.ndarray):
            target_img = torch.from_numpy(target_img).float()
            
        if source_img.shape != target_img.shape:
            target_img = F.interpolate(target_img.unsqueeze(0).unsqueeze(0), 
                                      size=source_img.shape[-2:], 
                                      mode='bilinear', 
                                      align_corners=False).squeeze(0).squeeze(0)
        return source_img, target_img
    
    def linear_mixup(self, source_img, target_img):
        return self.mixup(source_img, target_img, self.alpha)

    def _plot(self, source_img, result):
        source_img = source_img.squeeze().numpy()
        result = result.squeeze().numpy()

        fig, ax = plt.subplots(1, 2)
        ax[0].imshow(source_img, cmap='gray')
        ax[0].set_title('Source Image')
        ax[0].axis('off')
        ax[1].imshow(result, cmap='gray')
        ax[1].set_title('Result')
        ax[1].axis('off')
        plt.show()

    def __call__(self, source_img):
        self.randomize()
        
        if self.do_augment:
            try:
                source_img = torch.from_numpy(source_img).float()
            except TypeError:
                pass
            
            source_img = source_img.squeeze(0)

            if self.mixup_method == 'fft':
                target_img = self.sample_target_img()
                source_img, target_img = self._match_size(source_img, target_img)
                result = self.fft_mixup(source_img, target_img)
                #self._plot(source_img, result)
                return result.unsqueeze(0)
            
            elif self.mixup_method == 'svdna':
                target_decomp = self.sample_target_svd()
                result = self.svdna_mixup(source_img, target_decomp)
                #self._plot(source_img, result)
                return result.unsqueeze(0)
            
            elif self.mixup_method == 'linear':
                target_img = self.sample_target_img()
                source_img, target_img = self._match_size(source_img, target_img)
                result = self.linear_mixup(source_img, target_img)
                #self._plot(source_img, result)
                return result.unsqueeze(0)
            
        return source_img


class FFTMixupTransform(RandomizableTransform):
    """
    First augmentation in the pipeline. 256 normal source images come in
    and for each image, a random cirrus image (of the 10) is chosen.
    Both images are put into freq domain and shifted and a threshold for the frequency is set
    The lower the threshold, the more high frequency information is mixed between the images
    The higher the threshold, less high frequency information is mixed.
    The mixed image is shifted back and inverse fourier transformed.
    """
    def __init__(self, 
                 target_img_folder: str = 'data/few_shot_targets', 
                 mixup_prob: float = 0.3, 
                 mixup_threshold: float = 0.3,
                 mixup_alpha: float = 1.0,
                 img_size: list = [224,224],
                 device: str = 'cuda'):
        
        super().__init__()
        self.target_img_folder = Path(target_img_folder)

        self.mixup_prob = mixup_prob
        self.mixup_threshold = mixup_threshold
        self.mixup_alpha = mixup_alpha
        self.device = torch.device(device)

        self.do_augment = False
        self.alpha = None

        self.target_imgs = list(self.target_img_folder.glob('*.npz'))

        h, w = img_size
        self.mask = self.compute_circular_mask(h, w, center=(w//2, h//2), radius=int(min(h, w) * self.mixup_threshold))

    def compute_circular_mask(self, h, w, center=None, radius=None):
        """
        Compute a circular mask for the given image dimensions.
        
        Args:
            h: Height of the image"
            w: Width of the image"
            center: Center of the circle as (x, y) (default: (w/2, h/2))
            radius: Radius of the circle (default: min(w, h)/2)"
        """
        if center is None:
            center = (int(w/2), int(h/2))
        if radius is None:
            radius = torch.min(center[0], center[1], w-center[0], h-center[1])
        
        Y, X = torch.arange(w).unsqueeze(0), torch.arange(h).unsqueeze(1)
        dist_from_center = torch.sqrt((X - center[1])**2 + (Y-center[0])**2)

        mask = dist_from_center <= radius
        return mask

    def sample_target_img(self):
        img_file = self.R.choice(self.target_imgs)
        img = torch.from_numpy(np.load(img_file)['img']).float().to(self.device)
        return img

    def randomize(self):
        self.do_augment = self.R.random() < self.mixup_prob
    
    def match_size(self, source_img, target_img):
        if isinstance(target_img, np.ndarray):
            target_img = torch.from_numpy(target_img)
        if isinstance(source_img, np.ndarray):
            source_img = torch.from_numpy(source_img)

        if target_img.ndim == 2:
            target_img = target_img.unsqueeze(0).unsqueeze(0)

        if source_img.shape != target_img.shape:
            target_img = F.interpolate(target_img, 
                                       size=source_img.shape[-2:], 
                                       mode='bilinear').squeeze(0).squeeze(0)
        return source_img, target_img
    
    def fft_shift(self, img):
        img_fft = torch.fft.fftn(img, dim=(-2, -1))

        #shift the zero frequency component to the center
        img_fft_shifted = torch.fft.fftshift(img_fft, dim=(-2, -1))
        return img_fft_shifted
    
    def shift_and_inverse_fft(self, signal):
        torch.fft.ifftshift(signal, dim=(-2, -1))
        return torch.abs(torch.fft.ifftn(signal, dim=(-2, -1)))
    
    def mixup(self, source, target, alpha, mask):
        # mix up the two images in frequency domain above the threshold
        mixup = alpha * target + (1 - alpha) * source
        highfreq_mixup = mixup.clone()
        highfreq_mixup[..., mask] = source[..., mask] # low frequencies from source, high frequencies mixed/target
        return highfreq_mixup
    
    def __call__(self, source_img):
        self.randomize()
        
        if self.do_augment:
            try:
                source_img = torch.from_numpy(source_img).float()
            except TypeError:
                pass

            target_img = self.sample_target_img()
            source_img, target_img = self.match_size(source_img, target_img)

            source_fft, target_fft = self.fft_shift(source_img), self.fft_shift(target_img)
            target_fft = target_fft.unsqueeze(0).unsqueeze(0)

            result = self.mixup(source_fft, target_fft, alpha=self.mixup_alpha, mask=self.mask)
            result = self.shift_and_inverse_fft(result)

            return result

        return source_img
    



class DownUpSample(RandomizableTransform):
    def __init__(self, scale_factor: float = 0.5, prob: float = 0.5):
        super().__init__(prob=prob)
        self.scale_factor = scale_factor
        self.prob = prob

    def randomize(self):
        self.do_augment = self.R.random() < self.prob

    def __call__(self, img):
        self.randomize()
        if self.do_augment:
            b, c, h, w = img.shape
            down = F.interpolate(img, scale_factor=self.scale_factor, mode='bilinear', align_corners=False)
            up = F.interpolate(down, size=(h, w), mode='bilinear', align_corners=False)
            if torch.isnan(up).any():
                raise ValueError("NaN in downsampling")
            return torch.clamp(up, 0.0, 1.0)
        return img

    
class IntensityQuantization(RandomizableTransform):
    def __init__(self, num_bits=6, prob=0.5):
        super().__init__(prob=prob)
        self.levels = 2 ** num_bits
        self.prob = prob

    def randomize(self):
        self.do_augment = self.R.random() < self.prob

    def __call__(self, img):
        self.randomize()
        if self.do_augment:
            res = torch.round(img * (self.levels - 1)) / (self.levels - 1)
            if torch.isnan(res).any():
                raise ValueError("NaN in quantization")
            return torch.clamp(res, 0.0, 1.0)
        return img
    

class CLAHE(RandomizableTransform):
    def __init__(self, grid_size = [4, 8, 16], clip_limit_min = 1, clip_limit_max = 8, prob=0.5):
        super().__init__(prob=prob)
        self.grid_size = grid_size
        self.clip_limit_min = clip_limit_min
        self.clip_limit_max = clip_limit_max
        self.prob = prob

    def randomize(self):
        self.do_augment = self.R.random() < self.prob

        self._clip_limit = float(self.R.randint(self.clip_limit_min, self.clip_limit_max))
        self._grid_size_int = self.R.choice(self.grid_size)

        self._grid_size = (self._grid_size_int, self._grid_size_int)

    def __call__(self, img):
        self.randomize()
        if self.do_augment:
            img_safe = torch.clamp(img, min=0.0, max=1.0)
            res = equalize_clahe(img_safe, self._clip_limit, self._grid_size)
            if torch.isnan(res).any():
                raise ValueError("NaN in CLAHE")
            return torch.clamp(res, 0.0, 1.0)
        return img
    

class TranslatedCenterCrop(RandomizableTransform):
    def __init__(self, size, horiz_translation, vert_translation, prob=1.0):
        super().__init__(prob=prob)
        self.prob = prob

        self.translation = RandomAffine(degrees=0, translate=(horiz_translation, vert_translation), fill=0)
        self.center_crop = CenterCrop(size)

    def randomize(self):
        self.do_augment = self.R.random() < self.prob

    def __call__(self, img):
        self.randomize()
        if self.do_augment:
            transl = self.translation(img)
            res = self.center_crop(transl)
            return torch.clamp(res, 0.0, 1.0)
        img = self.center_crop(img) # always crop to keep consistency
        return img
    

class UnsharpMasking(RandomizableTransform):
    def __init__(self, kernel_size=(5, 5), sigma=(1.0, 1.0), border_pad='reflect', prob=0.5):
        """
        https://kornia.readthedocs.io/en/latest/filters.html#kornia.filters.unsharp_mask
        border_pad: 'constant', 'replicate', 'reflect', or 'circular'
        """
        super().__init__(prob=prob)
        self.kernel_size = kernel_size
        self.sigma = tuple(sigma)
        self.border_pad = border_pad
        self.prob = prob

    def randomize(self):
        self.do_augment = self.R.random() < self.prob

    def __call__(self, img):
        self.randomize()
        if self.do_augment:
            res = unsharp_mask(img, self.kernel_size, self.sigma, self.border_pad)
            if torch.isnan(res).any():
                raise ValueError("NaN in unsharp masking")
            return torch.clamp(res, 0.0, 1.0)
        return img
    

class MedianBlur(RandomizableTransform):
    def __init__(self, kernel_size=5, prob=0.5):
        """
        https://kornia.readthedocs.io/en/latest/filters.html#kornia.filters.median_blur
        """
        super().__init__(prob=prob)
        self.kernel_size = kernel_size
        self.prob = prob

    def randomize(self):
        self.do_augment = self.R.random() < self.prob

    def __call__(self, img):
        self.randomize()
        if self.do_augment:
            res = median_blur(img, self.kernel_size)
            if torch.isnan(res).any():
                raise ValueError("NaN in median blur")
            return torch.clamp(res, 0.0, 1.0)
        return img
    

class BrightnessAdjust(RandomizableTransform):
    def __init__(self, brightness_factor_min, brightness_factor_max, prob=0.5):
        super().__init__(prob=prob)
        
        self.brightness_factor_min = brightness_factor_min
        self.brightness_factor_max = brightness_factor_max
        self.prob = np.clip(prob, 0, 1)

        assert self.brightness_factor_min < self.brightness_factor_max, "brightness_factor_min must be less than brightness_factor_max"
        assert self.brightness_factor_min > 0, "brightness_factor_min must be greater than 0"
        assert self.brightness_factor_max > 0, "brightness_factor_max must be greater than 0"

    def randomize(self):
        self._do_augment = self.R.random() < self.prob
        self._brightness_factor = self.R.uniform(self.brightness_factor_min, self.brightness_factor_max)

        self._brightness_factor = round(self._brightness_factor, 2)

    def __call__(self, img):
        self.randomize()
        if self._do_augment:
            res = adjust_brightness(img, self._brightness_factor)
            if torch.isnan(res).any():
                raise ValueError("NaN in brightness adjustment")
            return torch.clamp(res, 0.0, 1.0)
        return img
    
    
class ContrastAdjust(RandomizableTransform):
    def __init__(self, contrast_factor_min, contrast_factor_max, prob=0.5):
        super().__init__(prob=prob)
        
        self.contrast_factor_min = contrast_factor_min
        self.contrast_factor_max = contrast_factor_max
        self.prob = np.clip(prob, 0, 1)

        assert self.contrast_factor_min < self.contrast_factor_max, "contrast_factor_min must be less than contrast_factor_max"
        assert self.contrast_factor_min > 0, "contrast_factor_min must be greater than 0"
        assert self.contrast_factor_max > 0, "contrast_factor_max must be greater than 0"

    def randomize(self):
        self._do_augment = self.R.random() < self.prob
        self._contrast_factor = self.R.uniform(self.contrast_factor_min, self.contrast_factor_max)

        self._contrast_factor = round(self._contrast_factor, 2)

    def __call__(self, img):
        self.randomize()
        if self._do_augment:
            res = adjust_contrast(img, self._contrast_factor)
            if torch.isnan(res).any():
                raise ValueError("NaN in contrast adjustment")
            return torch.clamp(res, 0.0, 1.0)
        return img
    

class SharpnessAdjust(RandomizableTransform):
    def __init__(self, sharpness_factor_min, sharpness_factor_max, prob=0.5):
        super().__init__(prob=prob)
        
        self.sharpness_factor_min = sharpness_factor_min
        self.sharpness_factor_max = sharpness_factor_max
        self.prob = np.clip(prob, 0, 1)

        assert self.sharpness_factor_min < self.sharpness_factor_max, "sharpness_factor_min must be less than sharpness_factor_max"
        assert self.sharpness_factor_min > 0, "sharpness_factor_min must be greater than 0"
        assert self.sharpness_factor_max > 0, "sharpness_factor_max must be greater than 0"

    def randomize(self):
        self._do_augment = self.R.random() < self.prob
        self._sharpness_factor = self.R.uniform(self.sharpness_factor_min, self.sharpness_factor_max)

        self._sharpness_factor = round(self._sharpness_factor, 2)

    def __call__(self, img):
        self.randomize()
        if self._do_augment:
            res = adjust_sharpness(img, self._sharpness_factor)
            if torch.isnan(res).any():
                raise ValueError("NaN in sharpness adjustment")
            return torch.clamp(res, 0.0, 1.0)
        return img
    

class GammaAdjust(RandomizableTransform):
    def __init__(self, gamma_factor_min, gamma_factor_max, prob=0.5, eps=1e-7):
        super().__init__(prob=prob)
        
        self.gamma_factor_min = gamma_factor_min
        self.gamma_factor_max = gamma_factor_max
        self.prob = np.clip(prob, 0, 1)
        self.eps = eps

        assert self.gamma_factor_min < self.gamma_factor_max, "gamma_factor_min must be less than gamma_factor_max"
        assert self.gamma_factor_min > 0, "gamma_factor_min must be greater than 0"
        assert self.gamma_factor_max > 0, "gamma_factor_max must be greater than 0"

    def randomize(self):
        self._do_augment = self.R.random() < self.prob
        self._gamma_factor = self.R.uniform(self.gamma_factor_min, self.gamma_factor_max)
        self._gamma_factor = round(self._gamma_factor, 2)

    def __call__(self, img):
        self.randomize()
        if self._do_augment:
            img_safe = torch.clamp(img, min=self.eps)
            res = adjust_gamma(img_safe, self._gamma_factor)
            if torch.isnan(res).any():
                raise ValueError("NaN in gamma adjustment")
            return torch.clamp(res, 0.0, 1.0)
        return img


class IntensityPerturbation(RandomizableTransform):
    def __init__(self, scale=(0.9, 1.1), shift=(-0.1, 0.1), prob: float = 0.5):
        super().__init__(prob=prob) 

        self.prob = np.clip(prob, 0.0, 1.0)
        self.scale_range = scale
        self.shift_range = shift

    def randomize(self):
        self._do_transform = self.R.random() < self.prob
        if self._do_transform:
            self._scale = self.R.uniform(*self.scale_range)
            self._shift = self.R.uniform(*self.shift_range)
            self._scale = round(self._scale, 2)
            self._shift = round(self._shift, 2)

    def __call__(self, img):
        self.randomize()
        if self._do_transform:
            res = img * self._scale + self._shift
            if torch.isnan(res).any():
                raise ValueError("NaN in intensity perturbation")
            return torch.clamp(res, 0.0, 1.0)
        return img


class Speckler(RandomizableTransform):
    def __init__(
        self,
        shape_param_min: float = 1.0,
        shape_param_max: float = 1.5,
        scale_param_min: float = 0.1,
        scale_param_max: float = 0.3,
        depth_factor_min: float = 1.0,
        depth_factor_max: float = 1.2,
        intensity_factor_min: float = 0.9,
        intensity_factor_max: float = 1.1,
        prob: float = 0.5):
        """
        Adds random speckle noise to OCT image.
        Speckle noise is gamma distributed and gets stronger with tissue depth.
        Higher image intensity leads to higher speckle variance.

        shape: shape of gamma distribution -> lower means more exponential-like, higher means more gaussian-like
        scale: lower scale decreases variance of speckle
        depth_factor: how strongly speckle increases with tissue depth
        intensity_factor: how much speckle variance increases with image intensity

        """
        super().__init__(prob=prob)
        
        self.shape_param_min = shape_param_min
        self.shape_param_max = shape_param_max
        self.scale_param_min = scale_param_min
        self.scale_param_max = scale_param_max
        self.depth_factor_min = depth_factor_min
        self.depth_factor_max = depth_factor_max
        self.intensity_factor_min = intensity_factor_min
        self.intensity_factor_max = intensity_factor_max
        self.prob = np.clip(prob, 0.0, 1.0)
        
        self._do_transform = False
        self._shape_param = 0.0
        self._scale_param = 0.0
        self._depth_factor = 0.0
        self._intensity_factor = 0.0

    def randomize(self):
        self._do_transform = self.R.random() < self.prob
        
        if self._do_transform:
            self._shape_param = self.R.uniform(self.shape_param_min, self.shape_param_max)
            self._scale_param = self.R.uniform(self.scale_param_min, self.scale_param_max)
            self._depth_factor = self.R.uniform(self.depth_factor_min, self.depth_factor_max)
            self._intensity_factor = self.R.uniform(self.intensity_factor_min, self.intensity_factor_max)

            self._shape_param = round(self._shape_param, 2)
            self._scale_param = round(self._scale_param, 2)
            self._depth_factor = round(self._depth_factor, 2) 
            self._intensity_factor = round(self._intensity_factor, 2)

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        """
        Apply speckle noise to the input image.
        
        Args:
            data: Input image tensor of shape (1, 1, 224, 224) or similar.
                 Assumes normalized values between 0 and 1.
        """
        self.randomize()
        
        if not self._do_transform:
            return img
        
        _, _, height, width = img.shape
        device = img.device
        
        # speckle increases linearly with depth
        depth_scaling = torch.linspace(1.0, self._depth_factor, height, device=device)
        depth_scaling = depth_scaling.view(1, 1, height, 1).expand_as(img)
        
        # get gamma noise # PABLO MOD
        b, c, height, width = img.shape
        gamma_noise = torch.from_numpy(
            self.R.gamma(
                shape=self._shape_param,
                scale=self._scale_param,
                size=(b, 1, height, width) 
            )
        ).to(device=device, dtype=img.dtype).expand(b, c, height, width)
        
        # make noise mean = 1 for scaling later
        gamma_noise = gamma_noise / self._shape_param / self._scale_param
        
        # apply depth scaling to speckle strength (first center around zero, then boost, then center around 1)
        gamma_noise = 1.0 + (gamma_noise - 1.0) * depth_scaling
        
        # intensity-dependent scaling (mean image intensity = speckle variance)
        intensity_scaling = self._intensity_factor * img + 0.01  # small constant to avoid zeros

        # higher intensity areas will have stronger noise variation
        speckle_factor = 1.0 + (gamma_noise - 1.0) * intensity_scaling
        
        # apply the speckle multiplicatively
        transformed_img = img * speckle_factor

        if torch.isnan(transformed_img).any():
            raise ValueError("NaN in speckler")

        return torch.clamp(transformed_img, 0.0, 1.0)

class PrintImgShape(nn.Module):
    def __init__(self, transform_name):
        super().__init__()
        self.transform_name = transform_name

    def forward(self, img):
        print(f"Image shape after {self.transform_name}: {img.shape}")
        return img
    

class FFTMixupTransformDebug(RandomizableTransform):
    """
    First augmentation in the pipeline. 256 normal source images come in
    and for each image, a random cirrus image (of the 10) is chosen.
    Both images are put into freq domain and shifted and a threshold for the frequency is set
    The lower the threshold, the more high frequency information is mixed between the images
    The higher the threshold, less high frequency information is mixed.
    The mixed image is shifted back and inverse fourier transformed.
    """
    def __init__(self, 
                 target_img_folder: str = 'data/few_shot_targets', 
                 mixup_prob: float = 0.3, 
                 mixup_threshold: float = 0.3,
                 mixup_alpha: float = 1.0,
                 img_size: list = [224,224]):
        
        super().__init__()
        self.target_img_folder = Path(target_img_folder)

        self.mixup_prob = mixup_prob
        self.mixup_threshold = mixup_threshold
        self.mixup_alpha = mixup_alpha

        self.do_augment = False
        self.alpha = None

        self.target_imgs = list(self.target_img_folder.glob('*.npz'))

        h, w = img_size
        self.mask = self.compute_circular_mask(h, w, center=(w//2, h//2), radius=int(min(h, w) * self.mixup_threshold))

    def compute_circular_mask(self, h, w, center=None, radius=None):
        """
        Compute a circular mask for the given image dimensions.
        
        Args:
            h: Height of the image"
            w: Width of the image"
            center: Center of the circle as (x, y) (default: (w/2, h/2))
            radius: Radius of the circle (default: min(w, h)/2)"
        """
        if center is None:
            center = (int(w/2), int(h/2))
        if radius is None:
            radius = torch.min(center[0], center[1], w-center[0], h-center[1])
        
        Y, X = torch.arange(w).unsqueeze(0), torch.arange(h).unsqueeze(1)
        dist_from_center = torch.sqrt((X - center[1])**2 + (Y-center[0])**2)

        mask = dist_from_center <= radius
        return mask

    def sample_target_img(self):
        img_file = self.R.choice(self.target_imgs)
        img = torch.from_numpy(np.load(img_file)['img'])
        return img

    def randomize(self):
        self.do_augment = self.R.random() < self.mixup_prob
    
    def match_size(self, source_img, target_img):
        if isinstance(target_img, np.ndarray):
            target_img = torch.from_numpy(target_img).float()
        if isinstance(source_img, np.ndarray):
            source_img = torch.from_numpy(source_img).float()

        if target_img.ndim == 2:
            target_img = target_img.unsqueeze(0).unsqueeze(0)

        if source_img.shape != target_img.shape:
            target_img = F.interpolate(target_img, 
                                       size=source_img.shape[-2:], 
                                       mode='bilinear').squeeze(0).squeeze(0)
        return source_img, target_img
    
    def fft_shift(self, img):
        img_fft = torch.fft.fftn(img, dim=(-2, -1))

        #amplitude = torch.abs(img_fft)
        #phase = torch.angle(img_fft)

        #shift the zero frequency component to the center
        img_fft_shifted = torch.fft.fftshift(img_fft, dim=(-2, -1))
        return img_fft_shifted
    
    def shift_and_inverse_fft(self, signal):
        torch.fft.ifftshift(signal, dim=(-2, -1))
        return torch.abs(torch.fft.ifftn(signal, dim=(-2, -1)))
    
    def mixup(self, source, target, alpha, mask):
        # mix up the two images in frequency domain above the threshold
        mixup = alpha * target + (1 - alpha) * source
        lowpass_mixup = mixup.clone()
        lowpass_mixup[..., mask] = source[..., mask]
        return lowpass_mixup, mixup
        
    
    def __call__(self, source_img):
        self.randomize()
        
        if self.do_augment:
            try:
                source_img = torch.from_numpy(source_img).float()
            except TypeError:
                pass

            target_img = self.sample_target_img()
            source_img, target_img = self.match_size(source_img, target_img)

            source_fft, target_fft = self.fft_shift(source_img), self.fft_shift(target_img)
            target_fft = target_fft.unsqueeze(0).unsqueeze(0)
            
            highfreq_source, lowfreq_source = source_fft.clone(), source_fft.clone()
            highfreq_target, lowfreq_target = target_fft.clone(), target_fft.clone()

            highfreq_source[..., self.mask] = 0
            lowfreq_source[..., ~self.mask] = 0
            highfreq_target[..., self.mask] = 0
            lowfreq_target[..., ~self.mask] = 0

            result, mixup = self.mixup(source_fft, target_fft, alpha=self.mixup_alpha, mask=self.mask)
            result = self.shift_and_inverse_fft(result)

            mixup = self.shift_and_inverse_fft(mixup)
            highfreq_source, lowfreq_source = self.shift_and_inverse_fft(highfreq_source), self.shift_and_inverse_fft(lowfreq_source)
            lowfreq_target, highfreq_target = self.shift_and_inverse_fft(lowfreq_target), self.shift_and_inverse_fft(highfreq_target)

            return result, target_img, mixup, highfreq_source, lowfreq_source, lowfreq_target, highfreq_target, self.mask

        return source_img
