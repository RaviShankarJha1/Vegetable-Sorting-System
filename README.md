# Vegetable Sorting System

**[Launch live demo ↗](https://ravishankarjha1.github.io/Vegetable-Sorting-System/)** — Try the sorting workflow with illustrative detections and a temporary local log.

I built this sorter for the kitchen at ISKCON Ravet, Pune. The camera dashboard identifies vegetables, pulses and rice varieties on a weighing platform. YOLOv10m detects the items, OpenCV draws the strongest detection, and the operator can save a result to Firebase Cloud Firestore. An optional serial link sends the prediction to an ESP controller.

![The sorter dashboard detecting onions in the camera feed](docs/images/sorter-dashboard.jpg)

![Camera frames reach YOLOv10m and the dashboard. The operator can save predictions to Firestore.](docs/architecture.svg)

## Model results

The selected YOLOv10m checkpoint distinguishes **23 classes**, including basmati, brown rice, sona masuri, poha and an empty scale. [Class order](classes.txt) follows the checkpoint, starting at ID 0.

| Precision | Recall | mAP@50 | mAP@50–95 |
| ---: | ---: | ---: | ---: |
| 82.35% | 83.34% | 86.95% | 83.30% |

The table shows object detection metrics recorded in the checkpoint on the validation split.

### Physical sorting trials

Under favorable conditions, the prototype sorted an estimated **93–94% of items correctly**. This estimate comes from observations of the physical sorter. It measures the final sorting outcome, which is separate from detection precision and mAP.

## Run the desktop dashboard

Use Python 3.11 with Tkinter, a webcam and a trusted Ultralytics detection checkpoint. The project weights, training images and credentials are kept outside this repository. Supply your own compatible weights or train them with the steps below.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python dashboard.py --weights .\best.pt
```

Select a camera and click **Start Camera**. The dashboard shows the highest-confidence box and a confidence bar for each class. Inference uses 640-pixel inputs and a 0.25 confidence threshold. Local preview works without an ESP or Firebase account.

### Save a detection to Firestore

Enable Cloud Firestore in your Firebase project. Configure Application Default Credentials on a trusted workstation. Keep the service account file outside the checkout.

```powershell
$env:GOOGLE_APPLICATION_CREDENTIALS = "C:\private\serviceAccountKey.json"
python dashboard.py --weights .\best.pt --firebase
```

Click **Log detection** to add one document to the `logs` collection. Each record contains the predicted `label`, numeric `confidence` rounded to three decimal places and a server-generated `timestamp`. No frames are uploaded. The same collection can support a future mobile history view.

### Connect an ESP

Enter the serial port and click **Connect ESP**. The dashboard sends the top prediction at 115200 baud as a newline-terminated record, for example `tomato,0.94`. Multiple frames can report the same item. The Python interface sends predictions only. Load-cell acquisition and actuator control are outside this repository.

## From image collection to training

1. **Collect candidates.** [collect.py](collect.py) uses BingImageCrawler to search for ingredients under different conditions, including close-ups, bulk grain and unwashed vegetables. Run `python collect.py --limit 10` to request up to ten images per query in `raw_images/`.
2. **Review manually.** The development collection included over 1,000 images. Remove irrelevant results and duplicates, review usage rights, and reconcile search terms with [classes.txt](classes.txt). Search folders are candidate groups, not annotation IDs.
3. **Annotate and split.** Create YOLO detection labels with normalized boxes. Keep related shots together when separating training and validation images. An earlier dataset used a different class map. Check each annotation against the final IDs before reusing it.
4. **Train.** Provide a local dataset YAML with `path`, `train`, `val` and a `names` list in the exact order in [classes.txt](classes.txt). The trainer checks that order before starting.

```powershell
python train.py --data .\dataset\data.yaml --weights yolov10m.pt --device 0
```

[train.py](train.py) uses the final fine-tuning schedule of 15 epochs, 512-pixel inputs, batch size 16 and mosaic and mixup augmentation. The reported run started from a previously trained YOLOv10m checkpoint. Pass that checkpoint with `--weights` to continue from the same starting point. Starting with generic weights will produce different results. Use `--device cpu` if CUDA is unavailable.
