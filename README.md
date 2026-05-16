# Road Damage Detection - Computer Vision Project

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.5%2B-green)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)
![License](https://img.shields.io/badge/License-MIT-yellow)

## 📋 Project Overview

A comprehensive Computer Vision pipeline for **Road Damage Detection (RDD2022)** implementing progressive development across three modules:

- **Module 1**: Foundations of Vision and Image Analysis (noise, filtering, preprocessing)
- **Module 2**: Classical Feature-Based Vision (SIFT, HOG, SVM, Random Forest)
- **Module 3**: Advanced Deep Learning (ResNet, Transfer Learning, YOLO-style detection)

The project includes both a command-line interface and an interactive GUI application for end-to-end damage detection.

## 🎯 Dataset

**RDD2022 - Road Damage Dataset**
- **Damage Types**: D00, D10, D20, D40 (pothole, pavement, lateral crack, longitudinal crack)
- **Splits**: Train, Validation, Test sets
- **Format**: YOLO labels with bounding box annotations
- **Location**: `dataset/` directory

## 📁 Project Structure

```
road-damage-detection/
├── README.md                        # Project documentation
├── LICENSE                          # MIT License
├── CONTRIBUTING.md                  # Contribution guidelines
├── requirements.txt                 # Python dependencies
├── COMMANDS.md                      # Essential commands reference
│
├── run_simple.py                    # Quick start - all modules demo
├── gui_application.py               # Interactive GUI application
├── experiment_logs_and_graphs.py    # Experiment logging utilities
│
├── src/                             # Source code modules
│   ├── __init__.py
│   ├── config.py                    # Configuration management
│   ├── seed_utils.py                # Reproducibility utilities
│   ├── utils.py                     # General utilities
│   ├── evaluation.py                # Metrics & evaluation functions
│   ├── visualization.py             # Plotting & visualization tools
│   ├── model_utils.py               # Model utilities & helpers
│   ├── module1_image_processing.py  # Image preprocessing, filtering
│   ├── module2_classical_features.py # Feature extraction & classical ML
│   └── module3_deep_learning.py     # Deep learning & transfer learning
│
├── dataset/                         # RDD2022 dataset
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── val/
│   │   ├── images/
│   │   └── labels/
│   └── test/
│       ├── images/
│       └── labels/
│
└── results/                         # Output results & artifacts
    ├── module1/
    ├── module2/
    └── module3/
```

## 🚀 Installation & Setup

```bash
# Create and activate virtual environment
python -m venv venv
# On Windows:
.\\venv\\Scripts\\Activate.ps1
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the complete pipeline
python run_simple.py

# Or launch the interactive GUI
python gui_application.py
```

## Modules

### Module 1: Foundations of Vision and Image Analysis
- Noise modeling (Gaussian, Salt & Pepper, Speckle)
- Image restoration (Gaussian, Median, Bilateral, NLM filters)
- Edge detection (Canny, Sobel, Prewitt, Laplacian)
- Quality metrics (PSNR, SSIM, MSE)

### Module 2: Classical Feature-Based Vision
- Keypoint detection (SIFT, SURF, FAST, ORB)
- Descriptors (HOG, LBP, GLCM, Hu Moments)
- Multiple classifiers (SVM, Random Forest, kNN, Gradient Boosting)
- Feature selection and dimensionality reduction

### Module 3: Deep Learning and Intelligent Vision
- Transfer learning (ResNet50, ResNet18, EfficientNet)
- Data augmentation and regularization
- Grad-CAM explainability
- Multi-class damage classification (4 damage types)

## Usage

### Command Line
```bash
python run_simple.py
```
Executes all three modules and generates results in the `results/` directory.

### GUI Application
```bash
python gui_application.py
```
Interactive application with:
- Module 1: Image processing demo
- Module 2: Classical feature classification
- Module 3: Deep learning prediction
- Results & Comparison tab

## Results

Output files are saved in the `results/` directory:
- `results/module1/module1_results.json` - Image processing metrics
- `results/module2/module2_results.json` - Classifier performance
- `results/module3/module3_results.json` - Deep learning metrics

## Key Features

✓ **Complete pipeline** - All 3 modules fully implemented
✓ **Modular design** - Each module can run independently
✓ **Scientific validation** - Comprehensive evaluation metrics
✓ **Explainability** - Grad-CAM visualization for deep learning
✓ **Reproducibility** - Fixed random seeds for consistent results
✓ **GUI interface** - Easy-to-use interactive application
✓ **Proper damage classification** - 4-class RDD2022 classification

## Technologies

- **Python 3.8+**
- **OpenCV** - Image processing
- **Scikit-learn** - Classical ML classifiers
- **PyTorch** - Deep learning
- **NumPy, Pandas** - Data processing
- **Matplotlib, Seaborn** - Visualization
- **Tkinter** - GUI framework

## Troubleshooting

**Issue**: Import errors for modules
- **Solution**: Ensure `src/` is in PYTHONPATH. The scripts automatically add it with `sys.path.insert(0, 'src')`

**Issue**: Dataset not found
- **Solution**: Verify dataset structure:
  - `dataset/train/images/` and `dataset/train/labels/`
  - `dataset/val/images/` and `dataset/val/labels/`
  - `dataset/test/images/` and `dataset/test/labels/`

**Issue**: GPU not detected (PyTorch)
- **Solution**: Ensure CUDA-compatible PyTorch is installed. For CPU-only: modify `config.py` to set device='cpu'

**Issue**: Out of memory
- **Solution**: Reduce batch size or image size in `COMMANDS.md` examples

## Citation

If using this project, please cite the RDD2022 dataset:
```bibtex
@dataset{rdd2022,
  title={Road Damage Detection 2022},
  year={2022}
}
```

## Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) for details on our code of conduct and the process for submitting pull requests.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact & Support

For issues, questions, or suggestions, please open an issue on GitHub.

---
**Last Updated**: May 2024 | **Project Status**: ✅ Stable