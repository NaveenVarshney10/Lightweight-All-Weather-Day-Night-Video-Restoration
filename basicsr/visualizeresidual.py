import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os

from basicsr.utils.options import parse
from basicsr.models import create_model
from torchvision import transforms
from einops import rearrange


def load_model(opt_path, checkpoint_path):
    """Load model from config and checkpoint"""
    opt = parse(opt_path, is_train=False)
    opt['path']['pretrain_network_g'] = checkpoint_path
    opt['dist'] = False
    
    model = create_model(opt)
    model.net_g.eval()
    
    return model, opt


def get_residuals(model, opt, input_tensor):
    """Extract residuals from model"""
    num_frames = opt['network_g']['num_frames']
    
    # Prepare input
    if len(input_tensor.shape) == 3:
        input_tensor = input_tensor.unsqueeze(0)
    if input_tensor.shape[0] == 1:
        input_tensor = input_tensor.repeat(num_frames, 1, 1, 1)
    
    B_T, C, H, W = input_tensor.shape
    T = num_frames
    B = B_T // T
    
    # Forward pass
    with torch.no_grad():
        x = model.net_g.patch_embed(input_tensor)
        x_before = model.net_g.blocks_before_temporal(x)
        skip = x_before
        
        x_temporal = rearrange(x_before, '(b t) c h w -> c (b t) h w', b=B, t=T)
        x_temporal = model.net_g.temporal_blocks(x_temporal)
        x_temporal = rearrange(x_temporal, 'c (b t) h w -> (b t) c h w', b=B, t=T)
        
        x_concat = torch.cat([x_temporal, skip], dim=1)
        x_after = model.net_g.blocks_after_temporal(x_concat)
        x_refined = model.net_g.refinement(x_after)
        
        residuals = model.net_g.output(x_refined)
        output = residuals + input_tensor
    
    return output, residuals


def visualize_enhanced(input_img, residuals, output_img, save_path):
    """Enhanced visualization with multiple residual views"""
    def to_numpy(img):
        img = img.detach().cpu().numpy()
        if img.shape[0] == 3:
            img = np.transpose(img, (1, 2, 0))
        return img
    
    input_np = to_numpy(input_img)
    residuals_np = to_numpy(residuals)
    output_np = to_numpy(output_img)
    
    # Create figure with 2 rows
    fig = plt.figure(figsize=(20, 10))
    gs = fig.add_gridspec(2, 5, hspace=0.3, wspace=0.3)
    
    # Row 1: Main images
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(np.clip(input_np, 0, 1))
    ax1.set_title('Input (with rain)', fontsize=14, fontweight='bold')
    ax1.axis('off')
    
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(np.clip(output_np, 0, 1))
    ax2.set_title('Output (derained)', fontsize=14, fontweight='bold')
    ax2.axis('off')
    
    # Difference (what was removed/added)
    diff = output_np - input_np
    ax3 = fig.add_subplot(gs[0, 2])
    diff_abs_max = max(abs(diff.min()), abs(diff.max())) + 1e-8
    im_diff = ax3.imshow(diff / diff_abs_max, cmap='RdBu', vmin=-1, vmax=1)
    ax3.set_title(f'Difference (Output - Input)\nRange: [{diff.min():.4f}, {diff.max():.4f}]', fontsize=11)
    ax3.axis('off')
    plt.colorbar(im_diff, ax=ax3, fraction=0.046)
    
    # Residuals (centered)
    ax4 = fig.add_subplot(gs[0, 3])
    res_abs_max = max(abs(residuals_np.min()), abs(residuals_np.max())) + 1e-8
    residuals_centered = residuals_np / res_abs_max
    im_res = ax4.imshow(residuals_centered, cmap='RdBu', vmin=-1, vmax=1)
    ax4.set_title(f'Residuals (model learned)\nRange: [{residuals_np.min():.4f}, {residuals_np.max():.4f}]', fontsize=11)
    ax4.axis('off')
    plt.colorbar(im_res, ax=ax4, fraction=0.046)
    
    # Residuals magnitude
    ax5 = fig.add_subplot(gs[0, 4])
    residuals_mag = np.abs(residuals_np)
    im_mag = ax5.imshow(residuals_mag, cmap='hot')
    ax5.set_title(f'Residual Magnitude\nMax: {residuals_mag.max():.4f}', fontsize=11)
    ax5.axis('off')
    plt.colorbar(im_mag, ax=ax5, fraction=0.046)
    
    # Row 2: Per-channel residuals
    channel_names = ['Red Channel', 'Green Channel', 'Blue Channel']
    for i in range(3):
        ax = fig.add_subplot(gs[1, i])
        residual_channel = residuals_np[:, :, i]
        abs_max_ch = max(abs(residual_channel.min()), abs(residual_channel.max())) + 1e-8
        
        im = ax.imshow(residual_channel / abs_max_ch, cmap='RdBu', vmin=-1, vmax=1)
        ax.set_title(f'{channel_names[i]}\n[{residual_channel.min():.4f}, {residual_channel.max():.4f}]', 
                    fontsize=10)
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046)
    
    # Statistics panel
    stats_text = f"""RESIDUAL STATISTICS:

Mean:      {residuals_np.mean():.6f}
Std:       {residuals_np.std():.6f}
Min:       {residuals_np.min():.6f}
Max:       {residuals_np.max():.6f}
Abs Mean:  {np.abs(residuals_np).mean():.6f}

Positive:  {(residuals_np > 0).mean()*100:.1f}%
Negative:  {(residuals_np < 0).mean()*100:.1f}%
Near-zero: {(np.abs(residuals_np) < 0.001).mean()*100:.1f}%

DIFFERENCE (Output - Input):
Mean:      {diff.mean():.6f}
Min:       {diff.min():.6f}
Max:       {diff.max():.6f}
"""
    
    ax_stats = fig.add_subplot(gs[1, 3:])
    ax_stats.text(0.05, 0.5, stats_text, fontsize=10, 
                  verticalalignment='center', family='monospace',
                  bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    ax_stats.axis('off')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved to {save_path}")
    plt.close()


def main():
    # Configuration
    opt_path = r'Deraining\Options\Deraining_Video_Restormer.yml'
    checkpoint_path = r'experiments\Deraining_Restormer_Video_Clip_Train\models\net_g_111744.pth'
    img_path = r'D:\NAVEEN\Database\Processed_DAY_Database\RainMotion_Test\input\a1_Rain_01_001\00001.jpg'
    output_dir = 'residual_visuals'
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    print("Loading model...")
    model, opt = load_model(opt_path, checkpoint_path)
    
    # Load image
    print("Loading image...")
    img = Image.open(img_path).convert('RGB')
    input_tensor = transforms.ToTensor()(img)
    
    # Move to GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    input_tensor = input_tensor.to(device)
    model.net_g.to(device)
    
    # Get residuals
    print("Running inference...")
    output, residuals = get_residuals(model, opt, input_tensor)
    
    # Print detailed statistics BEFORE visualization
    print("\n" + "="*70)
    print("DETAILED RESIDUAL ANALYSIS")
    print("="*70)
    print(f"\nInput range:     [{input_tensor.min().item():.6f}, {input_tensor.max().item():.6f}]")
    print(f"Output range:    [{output.min().item():.6f}, {output.max().item():.6f}]")
    print(f"Residuals range: [{residuals.min().item():.6f}, {residuals.max().item():.6f}]")
    print(f"\nResidual Mean:   {residuals.mean().item():.6f}")
    print(f"Residual Std:    {residuals.std().item():.6f}")
    print(f"Residual Median: {residuals.median().item():.6f}")
    
    # Check if residuals are too small
    if residuals.abs().max().item() < 1e-6:
        print("\n⚠️  WARNING: Residuals are extremely small (< 1e-6)!")
        print("    This might indicate:")
        print("    1. Model not properly trained")
        print("    2. Wrong checkpoint loaded")
        print("    3. Model architecture mismatch")
    elif residuals.abs().max().item() < 0.01:
        print("\n⚠️  NOTE: Residuals are very small (< 0.01)")
        print("    This is normal for well-trained models with good inputs")
    
    print("\nDifference (Output - Input):")
    diff = (output - input_tensor.repeat(output.shape[0], 1, 1, 1)).cpu()
    print(f"  Mean: {diff.mean().item():.6f}")
    print(f"  Min:  {diff.min().item():.6f}")
    print(f"  Max:  {diff.max().item():.6f}")
    print("="*70 + "\n")
    
    # Visualize with enhanced view
    print("Creating enhanced visualization...")
    img_name = os.path.splitext(os.path.basename(img_path))[0]
    save_path = os.path.join(output_dir, f'{img_name}_enhanced.png')
    
    visualize_enhanced(
        input_tensor.cpu(),
        residuals[0].cpu(),
        output[0].cpu(),
        save_path
    )
    
    print("\nDone!")


if __name__ == '__main__':
    main()