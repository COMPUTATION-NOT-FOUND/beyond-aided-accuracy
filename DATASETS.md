# Datasets and model lineage

This file lists every dataset behind the model weights in this repository, with its owner, link and licence. It also lists the sets used only for testing or in runs that never shipped.

**No images from any dataset are stored in this repository or inside the APK.** Only trained weights ship. If you own one of these datasets and want something changed or removed, open an issue on this repository.

The weights are released for **research use**. Two upstream terms set that limit: Objects365 allows non commercial research use only, and Ultralytics licenses weights trained from its checkpoints under AGPL-3.0. See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for the software side.

## 1. Which data trained which shipped model

| Asset | Model | Starting weights | Training data |
|---|---|---|---|
| `objects.tflite` | Ultralytics YOLO26n, 108 classes, 320 px, letterbox input (sha256 `35908120...`) | `yolo26n.pt`, Ultralytics, COCO pretrained, AGPL-3.0 | COCO 2017, Objects365 v2 (2 of the train patches), Open Images V7 (validation and test boxes for classes COCO lacks), the team's own home video frames, and the 13 Roboflow Universe sets in section 2.2 |
| `everyday.tflite` | MobileNetV3 Large classifier, 56 classes (sha256 `0eb8e1de...`) | torchvision `mobilenet_v3_large` ImageNet-1K V2, BSD-3-Clause | Dollar Street, Humans in the Loop release, only. Manifest digest `282c6745c5736649`, weights digest `18119c26ac4dfd45` |
| `ocr_det.onnx`, `ocr_rec.onnx` | PaddleOCR PP-OCRv6 tiny detection and small recognition | official PaddlePaddle ONNX files, Apache-2.0 | none by us. The recogniser's last layer is trimmed to ASCII classes, no retraining |
| `ocr_hand.onnx` | PaddleOCR PP-OCRv5 en_mobile recognition | official PaddlePaddle ONNX file, Apache-2.0 | none by us. Trimmed to ASCII classes as above |
| `words.txt` | OCR correction word list | Hermit Dave FrequencyWords, English 2018, CC BY-SA 4.0 | top 50k words trimmed to about 30k ASCII words, plus 134 packaging words we wrote (`training/tables/packaging_words.txt`) |
| `notes.tflite` | MobileNetV3 Large banknote classifier, 14 classes (sha256 `87cf7e2d...`) | torchvision `mobilenet_v3_large` ImageNet-1K V2, BSD-3-Clause | the Kaggle note set in section 3 only. Manifest digest `584e8830b35ef330`, weights digest `220a60bd10f7afd1`. Dollar Street photos and the set's `others` folder are the things to refuse |

## 2. Datasets in the shipped weights

### 2.1 Large public sets

| Dataset | Owner | Link | Licence | Used in | What we used |
|---|---|---|---|---|---|
| COCO 2017 | COCO Consortium | https://cocodataset.org | Annotations CC BY 4.0. Images keep their own Flickr licences | `objects.tflite` | train and val, with the YOLO label files from Ultralytics |
| Objects365 v2 | Megvii | https://www.objects365.org | Non commercial research use only, per the Objects365 terms | `objects.tflite` | train patches 0 and 1, 69,519 images, classes mapped to our list |
| Open Images V7 | Google | https://storage.googleapis.com/openimages/web/index.html | Annotations CC BY 4.0. Images listed as CC BY 2.0, Google gives no assurance per image | `objects.tflite` | validation and test boxes, only for classes COCO lacks |
| Dollar Street, "Daily Objects Around the World" release | Images by Gapminder, boxes by Humans in the Loop | https://humansintheloop.org/daily-objects-around-the-world-dataset/ and https://www.gapminder.org/dollar-street | The Kaggle release is marked CC0 1.0, and the boxes are CC0 1.0 by Humans in the Loop. Gapminder licenses the photos CC BY 4.0, so we credit "Free material from www.gapminder.org" as well | `everyday.tflite`, and `notes.tflite` as things to refuse | object boxes cropped to their own images, 15 classes held back as unknowns. Downloaded from Kaggle `humansintheloop/dollar-street-dataset` |

### 2.2 Roboflow Universe sets in `objects.tflite`

Each licence is the one stated in the export's `README.dataset.txt`. For every set we remapped labels to our class list and dropped exact copies, near copies and broken boxes. Boxes from our own model were added where an object was left unlabelled.

| Set | Owner (Roboflow workspace) | Link | Licence | Our class |
|---|---|---|---|---|
| Backpack v9 | muha | https://universe.roboflow.com/muha/backpack-ze02r | CC BY 4.0 | backpack |
| Bottle v1 | work2-rjplo | https://universe.roboflow.com/work2-rjplo/bottle-0exyr | CC BY 4.0 | bottle |
| Calculator v3 | dddd-aitpc | https://universe.roboflow.com/dddd-aitpc/calculator-fx9wa | CC BY 4.0 | calculator |
| Chager v3 | charger-fbhkw | https://universe.roboflow.com/charger-fbhkw/chager | CC BY 4.0 | phone charger, socket joins switch |
| Id card detection v2 | muhammad-salman-rhj8k | https://universe.roboflow.com/muhammad-salman-rhj8k/id-card-detection-pow5e | CC BY 4.0 | ID card |
| Laptop v1 | new-workspace-xp2sh | https://universe.roboflow.com/new-workspace-xp2sh/laptop-tgbyh | CC BY 4.0 | laptop |
| Medicine v2 | medicine-spswb | https://universe.roboflow.com/medicine-spswb/medicine-bxywx | CC BY 4.0 | medicine |
| Notebook v2 | study-group | https://universe.roboflow.com/study-group/notebook-eiabn | CC BY 4.0 | book |
| Phone v1 | mahmoud-upiln | https://universe.roboflow.com/mahmoud-upiln/phone-o9hze | CC BY 4.0 | cell phone |
| Plate count v2 | roboflow-54rk9 | https://universe.roboflow.com/roboflow-54rk9/plate-count-g8dz1 | CC BY 4.0 | plate |
| Pot v1 | prototpye1 | https://universe.roboflow.com/prototpye1/pot-jg3yc | CC BY 4.0 | pot |
| Stationary Items Dataset v8 | national-university-fast | https://universe.roboflow.com/national-university-fast/stationary-items-dataset | CC BY 4.0 | pen, eraser, sharpener, ruler |
| Wallet v2 | senior-project-final-datasets | https://universe.roboflow.com/senior-project-final-datasets/wallet-nfk4a | Public Domain | wallet |

### 2.3 Data we collected

| Data | Licence | Released | Note |
|---|---|---|---|
| Frames from the team's own home video clips | owned by the authors | no | Used to tune `objects.tflite` on Pakistani home scenes. Filmed by the team, no faces, no study participants. |

## 3. The banknote model

The banknote classifier was trained on this public set only:

| Dataset | Owner | Link | Licence | What we used |
|---|---|---|---|---|
| Pakistani Currency Notes Image dataset | Muhammad Ammar Abid (Kaggle) | https://www.kaggle.com/datasets/muhammadammarabid/pakistanicurrencydataset | CC0 Public Domain, as shown on Kaggle | 14 folders, `10_front` to `5000_back`, 3,611 photos split 2,629 train, 500 val and 482 test. The `others` folder, 280 photos, is used as things to refuse |

The download date was recorded at the time, but the page was not. We matched our copy to this page later. The page says about 3,611 images, and our 14 note folders hold exactly 3,611.

All 27,519 Dollar Street photos (section 2.1) were also used as things the model must refuse.

## 4. Used only for testing, not in any shipped weight

| Dataset | Owner | Link | Licence | Use |
|---|---|---|---|---|
| COCO-Text v2 | Veit et al., on COCO images | https://bgshih.github.io/cocotext/ | Annotations CC BY 4.0, COCO image terms | 500 validation photos for the OCR comparison |
| Handwriting Recognition, handwritten names (`written_name_test_v2.csv`) | a Kaggle user | page not recorded | not checked | 500 test crops for the handwriting OCR comparison. Nothing from it is in the repository or any weight |
| PKR Currency Detection v1 | sadiaworkspace (Roboflow) | https://universe.roboflow.com/sadiaworkspace/pkr-currency-detection-hlclk | CC BY 4.0 | a one class note finder. It is wired into the code but no finder model ships |

## 5. Tried in later runs, not in any shipped weight

These sets went into later everyday model runs. None of those runs shipped, so none of these sets is in any weight in this repository. Their label tables are kept in `training/tables/` for anyone who wants to retrain.

| Dataset | Owner | Link | Licence |
|---|---|---|---|
| Grocery Store Dataset | Klasson, Zhang and KjellstrÃ¶m, WACV 2019 | https://github.com/marcusklasson/GroceryStoreDataset | MIT |
| Cooking v2 | yolo-waasg (Roboflow) | https://universe.roboflow.com/yolo-waasg/cooking-pmkfg | CC BY 4.0 |
| Workspace v1, 30 images | nguyeen-doan (Roboflow) | https://universe.roboflow.com/nguyeen-doan/workspace-urajh | CC BY 4.0 |
| CarMakePakistanCV v3 | nust-kazcx (Roboflow) | https://universe.roboflow.com/nust-kazcx/carmakepakistancv | CC BY 4.0 |
| Pakistan Foods v7 | vision-vzpqy (Roboflow) | https://universe.roboflow.com/vision-vzpqy/pakistan-foods | CC BY 4.0 |
| SpiceVision, Bangladeshi spices | Rahman et al., Southeast University, Mendeley Data, DOI 10.17632/xpvm6d6k6h.1 | https://data.mendeley.com/datasets/xpvm6d6k6h/1 | CC BY 4.0 |
| RP2K retail products, a subset | Peng Cheng Laboratory | https://openi.pcl.ac.cn/thomas-yanxin/rp2k/datasets | not checked |

### Looked at and not used

Nothing from these is in the repository or in any weight. Cooking (project-ufzaw/cooking-sl4m5), Pot (5-l1rn9/pot-zhk4s), Workspace with 130 images (project-erufs/workspace-drw4t, its labels did not fit our classes), the Roboflow Urdu text sets, Currency PKR (project-wrakq/currency-pkr-ve), PKR 5000 verification (rajas-workspace-fhlm5/pkr-5000-verification), the VCCA grocery store set (marcusklasson/vcca_grocerystore), Grocery Shelves (Kaggle unidpro/grocery-shelves), Seg-Food on IEEE DataPort, and the RF-DETR Nano LiteRT model (litert-community on Hugging Face).

## 6. How to credit these sets

If you use the weights in this repository, cite our paper (see [CITATION.cff](CITATION.cff)) and credit the sets above. A short form that meets the CC BY 4.0 terms:

> The object detector was trained on COCO 2017 (CC BY 4.0), Objects365 v2 (research use), Open Images V7 (CC BY 4.0) and 13 Roboflow Universe datasets (CC BY 4.0 and Public Domain) listed in DATASETS.md. The everyday classifier was trained on Dollar Street images by Gapminder (CC BY 4.0) with annotations by Humans in the Loop (CC0 1.0). The banknote classifier was trained on the Pakistani Currency Notes Image dataset by Muhammad Ammar Abid (CC0).
