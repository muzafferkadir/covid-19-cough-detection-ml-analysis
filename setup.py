"""
COVID-19 Cough Classification - Project Setup
Downloads Coswara and Virufy datasets, installs requirements, and prepares the environment.

Usage:
    python setup.py                    # Full setup (both datasets)
    python setup.py --dataset coswara  # Only Coswara
    python setup.py --dataset virufy   # Only Virufy
    python setup.py --skip-clone       # Skip git clone if already done
"""

import os
import subprocess
import sys
from pathlib import Path
import zipfile
import shutil

# Paths
PROJECT_DIR = Path(__file__).parent
COSWARA_DIR = PROJECT_DIR / "Coswara-Data"
VIRUFY_DIR = PROJECT_DIR / "Virufy-Data"
CACHE_DIR_COSWARA = PROJECT_DIR / "cached_features" / "coswara_clean"
CACHE_DIR_VIRUFY = PROJECT_DIR / "cached_features" / "virufy_clean"
CHECKPOINTS_DIR = PROJECT_DIR / "checkpoints"


def run_command(cmd, cwd=None):
    """Run a shell command."""
    print(f"\n$ {cmd}")
    result = subprocess.run(cmd, shell=True, cwd=cwd)
    return result.returncode == 0


def check_git():
    """Check if git is installed."""
    try:
        subprocess.run(["git", "--version"], capture_output=True)
        return True
    except FileNotFoundError:
        return False


def clone_coswara():
    """Clone Coswara-Data repository."""
    if COSWARA_DIR.exists():
        print(f"✓ Coswara-Data already exists at {COSWARA_DIR}")
        return True
    
    print("\n" + "="*60)
    print("Downloading Coswara Dataset...")
    print("="*60)
    print("This may take a while (~5GB data)")
    
    if not check_git():
        print("ERROR: Git is not installed!")
        print("Please install Git from https://git-scm.com/")
        return False
    
    # Clone with depth 1 to save time (no history)
    success = run_command(
        f'git clone --depth 1 https://github.com/iiscleap/Coswara-Data.git "{COSWARA_DIR}"',
        cwd=PROJECT_DIR
    )
    
    if success:
        print("✓ Coswara-Data downloaded successfully")
    else:
        print("✗ Failed to download Coswara-Data")
        print("\nManual download:")
        print("  1. Go to https://github.com/iiscleap/Coswara-Data")
        print("  2. Download as ZIP")
        print(f"  3. Extract to {COSWARA_DIR}")
    
    return success


def clone_virufy():
    """Clone Virufy-Data repository."""
    if VIRUFY_DIR.exists():
        print(f"✓ Virufy-Data already exists at {VIRUFY_DIR}")
        return True
    
    print("\n" + "="*60)
    print("Downloading Virufy Dataset...")
    print("="*60)
    
    if not check_git():
        print("ERROR: Git is not installed!")
        print("Please install Git from https://git-scm.com/")
        return False
    
    # Clone with depth 1 to save time (no history)
    success = run_command(
        f'git clone --depth 1 https://github.com/virufy/virufy-data.git "{VIRUFY_DIR}"',
        cwd=PROJECT_DIR
    )
    
    if success:
        print("✓ Virufy-Data downloaded successfully")
    else:
        print("✗ Failed to download Virufy-Data")
        print("\nManual download:")
        print("  1. Go to https://github.com/virufy/virufy-data")
        print("  2. Download as ZIP")
        print(f"  3. Extract to {VIRUFY_DIR}")
    
    return success


def extract_audio_files():
    """Extract audio files from zip archives."""
    extracted_dir = COSWARA_DIR / "Extracted_data"
    
    if extracted_dir.exists() and any(extracted_dir.iterdir()):
        print(f"✓ Audio files already extracted at {extracted_dir}")
        return True
    
    print("\n" + "="*60)
    print("Extracting audio files...")
    print("="*60)
    
    extracted_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all zip files
    zip_files = list(COSWARA_DIR.glob("*.zip"))
    
    if not zip_files:
        print("No zip files found in Coswara-Data")
        print("Checking if data is already extracted...")
        
        # Check for date folders directly
        date_folders = [d for d in COSWARA_DIR.iterdir() if d.is_dir() and d.name.startswith("202")]
        if date_folders:
            print(f"Found {len(date_folders)} date folders, moving to Extracted_data...")
            for folder in date_folders:
                dest = extracted_dir / folder.name
                if not dest.exists():
                    shutil.move(str(folder), str(dest))
            return True
        return False
    
    print(f"Found {len(zip_files)} zip files to extract")
    
    for zip_file in zip_files:
        print(f"  Extracting {zip_file.name}...")
        try:
            with zipfile.ZipFile(zip_file, 'r') as zf:
                zf.extractall(extracted_dir)
        except Exception as e:
            print(f"  Warning: Could not extract {zip_file.name}: {e}")
    
    print("✓ Audio files extracted")
    return True


def create_directories():
    """Create necessary directories."""
    dirs = [
        CACHE_DIR_COSWARA,
        CACHE_DIR_VIRUFY,
        CHECKPOINTS_DIR,
        PROJECT_DIR / "results"
    ]
    
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    
    print("✓ Directories created")


def check_combined_data():
    """Check if combined_data.csv exists."""
    csv_path = COSWARA_DIR / "combined_data.csv"
    
    if csv_path.exists():
        print(f"✓ Metadata file found: {csv_path}")
        return True
    
    print(f"✗ Metadata file not found: {csv_path}")
    print("\nThe Coswara-Data repository should contain combined_data.csv")
    print("Please check if the download was complete.")
    return False


def run_preprocessing():
    """Run the preprocessing script."""
    print("\n" + "="*60)
    print("Running feature extraction...")
    print("="*60)
    
    # Check if cache already exists for Coswara
    index_file_coswara = CACHE_DIR_COSWARA / "_index.npz"
    index_file_virufy = CACHE_DIR_VIRUFY / "_index.npz"
    
    if index_file_coswara.exists() and index_file_virufy.exists():
        print("✓ Features already extracted (cache exists)")
        response = input("Re-extract features? (y/N): ").strip().lower()
        if response != 'y':
            return True
    
    # Run Coswara preprocessing
    if COSWARA_DIR.exists():
        print("\nProcessing Coswara dataset...")
        success = run_command(f'"{sys.executable}" preprocess.py', cwd=PROJECT_DIR)
        if success:
            print("✓ Coswara features extracted")
        else:
            print("✗ Coswara feature extraction failed")
    
    # Run Virufy preprocessing  
    if VIRUFY_DIR.exists():
        print("\nProcessing Virufy dataset...")
        success = run_command(f'"{sys.executable}" preprocess_virufy.py', cwd=PROJECT_DIR)
        if success:
            print("✓ Virufy features extracted")
        else:
            print("✗ Virufy feature extraction failed")
    
    return True


def install_requirements():
    """Install Python requirements."""
    print("\n" + "="*60)
    print("Installing Python requirements...")
    print("="*60)
    
    req_file = PROJECT_DIR / "requirements.txt"
    if req_file.exists():
        success = run_command(f'"{sys.executable}" -m pip install -r requirements.txt', cwd=PROJECT_DIR)
        if success:
            print("✓ Requirements installed")
        else:
            print("✗ Failed to install requirements")
        return success
    else:
        print("✗ requirements.txt not found")
        return False


def print_summary():
    """Print setup summary and next steps."""
    print("\n" + "="*60)
    print("SETUP COMPLETE! 🎉")
    print("="*60)
    
    print("\nProject structure:")
    print(f"  {PROJECT_DIR}/")
    print(f"  ├── preprocess.py        # Coswara feature extraction")
    print(f"  ├── preprocess_virufy.py # Virufy feature extraction")
    print(f"  ├── train.py             # Model training")
    print(f"  ├── run_all_ablation.py  # Run all ablation experiments")
    print(f"  ├── Coswara-Data/        # Coswara dataset (2078 samples)")
    print(f"  ├── Virufy-Data/         # Virufy dataset (121 samples)")
    print(f"  ├── cached_features/     # Extracted features")
    print(f"  └── results/             # Experiment results")
    
    print("\nNext steps:")
    print("  1. Activate virtual environment:")
    print("     .\\venv\\Scripts\\Activate.ps1")
    print()
    print("  2. Run ablation study:")
    print("     python run_all_ablation.py")
    print()
    print("  3. Train single model:")
    print("     python train.py --model cnn1d --feature_set delta --preprocessed")
    print()
    print("  4. Cross-dataset evaluation:")
    print("     python train.py --model cnn1d --cross_dataset")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Setup COVID-19 Cough Classification Project')
    parser.add_argument('--dataset', choices=['coswara', 'virufy', 'both'], default='both',
                       help='Which dataset to download (default: both)')
    parser.add_argument('--skip-clone', action='store_true', help='Skip cloning datasets')
    parser.add_argument('--skip-extract', action='store_true', help='Skip extracting audio files')
    parser.add_argument('--skip-preprocess', action='store_true', help='Skip feature extraction')
    parser.add_argument('--skip-requirements', action='store_true', help='Skip installing requirements')
    
    args = parser.parse_args()
    
    print("="*60)
    print("COVID-19 Cough Classification - Project Setup")
    print("="*60)
    
    # Install requirements first
    if not args.skip_requirements:
        install_requirements()
    
    # Create directories
    create_directories()
    
    # Clone datasets
    if not args.skip_clone:
        if args.dataset in ['coswara', 'both']:
            if not clone_coswara():
                print("\n⚠ Coswara download incomplete. Please download manually.")
        
        if args.dataset in ['virufy', 'both']:
            if not clone_virufy():
                print("\n⚠ Virufy download incomplete. Please download manually.")
    
    # Check metadata (Coswara)
    if args.dataset in ['coswara', 'both'] and COSWARA_DIR.exists():
        check_combined_data()
    
    # Extract audio files (Coswara)
    if not args.skip_extract and COSWARA_DIR.exists():
        extract_audio_files()
    
    # Run preprocessing
    if not args.skip_preprocess:
        run_preprocessing()
    
    # Print summary
    print_summary()


if __name__ == "__main__":
    main()
