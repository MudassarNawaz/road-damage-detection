# Road Damage Detection — Essential Commands (Windows PowerShell)

Use these commands from the project root in Windows PowerShell.

## 1) Setup (once)
```powershell
py -m venv .venv; .\.venv\Scripts\Activate.ps1; python -m pip install -U pip; pip install -r requirements.txt
```

## 2) Run the GUI (full presentation)
```powershell
python gui_application.py
```

## 3) Quick Demo (all modules, fast)
```powershell
python run_simple.py
```

## 4) Train Module 3 (fast, good quality)
- ResNet18, 3 epochs, 192px input
```powershell
python -c "from src.module3_deep_learning import run_module3; run_module3(data_dir='dataset', output_dir='results/module3', epochs=1, batch_size=32, model_type='resnet18', img_size=192)"
```

## 5) Crack Detection Only (bounding boxes over test set)
```powershell
python -c "from src.module3_deep_learning import CrackDetector; import json,os; os.makedirs('results/module3', exist_ok=True); det=CrackDetector(min_box_area=200, canny1=40, canny2=120); res=det.run_on_folder('dataset/test/images','dataset/test/labels','results/module3/detections'); open('results/module3/detection_summary.json','w').write(json.dumps(res['summary'], indent=2))"
```

## 6) Generate Visualizations (training curves, confusion matrix, PR curves)
```powershell
python -c "from src.visualization import generate_all_visualizations; generate_all_visualizations('results','results/visualizations')"
```

## 7) Open Results Folder (optional)
```powershell
Invoke-Item .\results\
```

Notes:
- Ensure dataset folders exist: `dataset/train/images`, `dataset/val/images`, `dataset/test/images` and optional YOLO labels in `dataset/test/labels`.
- Trained artifacts and plots are saved under `results/`.
