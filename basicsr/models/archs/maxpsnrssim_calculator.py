import re

def extract_average_validation_metrics(file_path):
    """
    Extract maximum PSNR and SSIM values from 'Validation AVERAGE' entries in training log file.
    
    Args:
        file_path: Path to the log file
        
    Returns:
        dict: Dictionary containing max PSNR, max SSIM and their corresponding values
    """
    validation_data = []
    
    # Regular expression for iteration number (appears before validation)
    iter_pattern = r'Multi-Dataset Validation \(iter (\d+)\)'
    
    # Regular expression for Validation AVERAGE line
    avg_validation_pattern = r'Validation AVERAGE \(\d+ datasets\),\s+# psnr:\s+([\d.]+)\s+# ssim:\s+([\d.]+)'
    
    current_iter = None
    
    try:
        with open(file_path, 'r') as file:
            for line in file:
                # Check for validation iteration number
                iter_match = re.search(iter_pattern, line)
                if iter_match:
                    current_iter = int(iter_match.group(1))
                
                # Check for Validation AVERAGE results
                avg_val_match = re.search(avg_validation_pattern, line)
                if avg_val_match and current_iter is not None:
                    psnr = float(avg_val_match.group(1))
                    ssim = float(avg_val_match.group(2))
                    
                    # Calculate epoch from iteration (based on 1164 iters per epoch from log)
                    epoch = current_iter // 1164
                    
                    validation_data.append({
                        'psnr': psnr, 
                        'ssim': ssim, 
                        'iteration': current_iter,
                        'epoch': epoch
                    })
        
        if not validation_data:
            print("No 'Validation AVERAGE' data found in the file.")
            return None
        
        # Find max PSNR and its corresponding SSIM
        max_psnr_entry = max(validation_data, key=lambda x: x['psnr'])
        
        # Find max SSIM and its corresponding PSNR
        max_ssim_entry = max(validation_data, key=lambda x: x['ssim'])
        
        results = {
            'max_psnr': max_psnr_entry['psnr'],
            'ssim_at_max_psnr': max_psnr_entry['ssim'],
            'iteration_at_max_psnr': max_psnr_entry['iteration'],
            'epoch_at_max_psnr': max_psnr_entry['epoch'],
            'max_ssim': max_ssim_entry['ssim'],
            'psnr_at_max_ssim': max_ssim_entry['psnr'],
            'iteration_at_max_ssim': max_ssim_entry['iteration'],
            'epoch_at_max_ssim': max_ssim_entry['epoch'],
            'total_validations': len(validation_data)
        }
        
        return results
        
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found.")
        return None
    except Exception as e:
        print(f"Error reading file: {e}")
        return None


def main():
    # Get file path from user
    file_path = input("Enter the log file path: ")
    
    results = extract_average_validation_metrics(file_path)
    
    if results:
        print("\n" + "="*60)
        print("VALIDATION AVERAGE METRICS SUMMARY")
        print("="*60)
        print(f"\nTotal validations found: {results['total_validations']}")
        print("\n" + "-"*60)
        print("MAXIMUM PSNR:")
        print("-"*60)
        print(f"  PSNR: {results['max_psnr']:.4f}")
        print(f"  Corresponding SSIM: {results['ssim_at_max_psnr']:.4f}")
        print(f"  Epoch: {results['epoch_at_max_psnr']}")
        print(f"  Iteration: {results['iteration_at_max_psnr']:,}")
        
        print("\n" + "-"*60)
        print("MAXIMUM SSIM:")
        print("-"*60)
        print(f"  SSIM: {results['max_ssim']:.4f}")
        print(f"  Corresponding PSNR: {results['psnr_at_max_ssim']:.4f}")
        print(f"  Epoch: {results['epoch_at_max_ssim']}")
        print(f"  Iteration: {results['iteration_at_max_ssim']:,}")
        print("="*60)


if __name__ == "__main__":
    main()