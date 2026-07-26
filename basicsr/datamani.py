import os
import shutil
from pathlib import Path

def organize_images_in_batches(input_folder, output_folder, batch_size=10):
    """
    Organize images from subfolders into batches of specified size.
    
    Args:
        input_folder (str): Path to input folder containing subfolders with images
        output_folder (str): Path to output folder where organized batches will be saved
        batch_size (int): Number of images per batch (default: 10)
    """
    
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Get all subfolders in input directory
    input_path = Path(input_folder)
    
    if not input_path.exists():
        print(f"Error: Input folder '{input_folder}' does not exist!")
        return
    
    # Iterate through each subfolder
    for subfolder in sorted(input_path.iterdir()):
        if not subfolder.is_dir():
            continue
            
        subfolder_name = subfolder.name
        print(f"\nProcessing folder: {subfolder_name}")
        
        # Get all image files (common image extensions)
        image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp'}
        images = sorted([
            f for f in subfolder.iterdir() 
            if f.is_file() and f.suffix.lower() in image_extensions
        ])
        
        if not images:
            print(f"  No images found in {subfolder_name}, skipping...")
            continue
        
        total_images = len(images)
        print(f"  Found {total_images} images")
        
        # Calculate number of batches needed
        num_batches = (total_images + batch_size - 1) // batch_size
        
        # Process each batch
        for batch_num in range(num_batches):
            batch_folder_name = f"{subfolder_name}_{batch_num + 1:02d}"
            batch_output_path = Path(output_folder) / batch_folder_name
            os.makedirs(batch_output_path, exist_ok=True)
            
            start_idx = batch_num * batch_size
            end_idx = min(start_idx + batch_size, total_images)
            
            # Copy images for this batch
            batch_images = images[start_idx:end_idx]
            
            for img in batch_images:
                dest_path = batch_output_path / img.name
                shutil.copy2(img, dest_path)
            
            # If this is the last batch and has fewer than batch_size images
            images_in_batch = len(batch_images)
            if images_in_batch < batch_size:
                last_image = batch_images[-1]
                last_image_stem = last_image.stem  # filename without extension
                last_image_ext = last_image.suffix
                
                # Replicate the last image to fill the batch
                copies_needed = batch_size - images_in_batch
                print(f"  Batch {batch_num + 1}: Replicating last image {copies_needed} times")
                
                for i in range(copies_needed):
                    copy_name = f"{last_image_stem}_copy{i + 1}{last_image_ext}"
                    dest_path = batch_output_path / copy_name
                    shutil.copy2(last_image, dest_path)
            
            print(f"  Created {batch_folder_name} with {batch_size} images")
    
    print(f"\n✓ Processing complete! Output saved to: {output_folder}")


if __name__ == "__main__":
    # Get input and output folder paths from user
    input_folder = input("Enter input folder path: ").strip()
    output_folder = input("Enter output folder path: ").strip()
    
    # Run the organization
    organize_images_in_batches(input_folder, output_folder)