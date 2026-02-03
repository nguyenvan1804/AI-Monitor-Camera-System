# Hosting YOLOv11-pose With FastAPI

## Directory Structure

```shell
|____yolofastapi
| |____routers
| | |______init__.py
| | |____yolo.py
| |______init__.py
| |____schemas
| | |____yolo.py
| |____detectors
| | |______init__.py
| | |____yolov8.py
| |____main.py
```
Within there, there are a few directories:

1. `routers` - The endpoints / REST routers that our application will expose.
               If, for example, you wanted to add a new `GET` endpoint, you
               could add that in this directory.
2. `schemas` - This directory will show our request/response schemas that our
               routers will either expect or return. Pydantic makes the 
               serialization of these objects a breeze!
3. `detectors` - This is the fun stuff! We will put our `yolo` or other detection
                 models/wrappers in this directory. In our example, we will only
                 using `yolov11n-pose`.

## Schemas
We will only have a single response schema in our API. Essentially, it will
be a data-type class which returns a few things to the user:

1. The id of the uploaded image
2. The labels our detector found

For example, a response might look like

```json
{
  "id": 1,
  "labels": [
    "person"
  ]
}
```

In python, it's really easy to use `pydantic` to do a lot of this
heavy lifting for us:

```python
from pydantic import BaseModel
from typing import Set

class ImageAnalysisResponse(BaseModel):
    id: int
    labels: Set[str]
```

`pydantic.BaseModel` automatically handles serialization and validation,
so FastAPI can return this object directly as a JSON response.

In addition to simple label detection, our model can also return more detailed information — including bounding boxes, confidence scores, and keypoints for pose estimation.

Here’s how we define those schemas:
```python
from pydantic import BaseModel
from typing import List, Set, Tuple

class Detection(BaseModel):
    label: str
    confidence: float
    bbox: List[float]       # [x_min, y_min, x_max, y_max]
    keypoints: List[Tuple[float, float]]  # [(x1, y1), (x2, y2), ...]

class ImageDetectionsResponse(BaseModel):
    id: int
    detections: List[Detection]
```

Example JSON response:

```json
{
  "id": 5,
  "detections": [
    {
      "label": "person",
      "confidence": 0.97,
      "bbox": [32.5, 45.2, 180.3, 320.1],
      "keypoints": [
        [45.0, 60.2],
        [48.2, 110.3],
        [60.1, 160.0]
      ]
    }
  ]
}
```

## Routers
I now want to dive in to the top level or the entrypoint of our API. The 
entrypoint of APIs are typically their routes (aka endpoints). Our API is
going to support three endpoints:

1. Upload an image and run yolo on it
2. Download an image that yolo annotated for us
3. Retrieve detection information (bounding boxes + keypoints)

Let's start with by creating our router:

```python
# For API operations and standards
from fastapi import APIRouter, UploadFile, Response, status, HTTPException
# Our detector objects
from yolofastapi.detectors import yolov8
# For encoding images
import cv2
# For response schemas
from yolofastapi.schemas.yolo import ImageAnalysisResponse

router = APIRouter(tags=["Image Upload and analysis"], prefix="/yolo")
# In-memory caches for annotated images and detections
images = []
detections_list = []
```
We use an in-memory store for simplicity.
In production, these images and detection results should be saved to persistent storage.

Now, we can add our first endpoint!

1. Upload and Analyze Image

```python
@router.post("/",
    status_code=status.HTTP_201_CREATED,
    responses={201: {"description": "Successfully Analyzed Image."}},
    response_model=ImageAnalysisResponse,
)
async def yolo_image_upload(file: UploadFile) -> ImageAnalysisResponse:
    """Upload ảnh và chạy YOLO11m-pose"""
    contents = await file.read()
    dt = yoloPose.YoloPose(chunked=contents)

    frame, labels = await dt()
    results = dt.score_frame(frame)
    detections = dt.extract_detections(results)

    success, encoded_image = cv2.imencode(".png", frame)
    images.append(encoded_image)
    detections_list.append(detections)
    
    return ImageAnalysisResponse(id=len(images), labels=labels)
```

In this endpoint:
- Accepts a multi-part uploaded image (UploadFile)
- Runs YOLOv11-pose inference using YoloPose
- Returns the image ID and labels detected
- Stores the annotated image and detections in memory

2. Download Annotated Image

```python
@router.get(
    "/{image_id}",
    status_code=status.HTTP_200_OK,
    responses={
        200: {"content": {"image/png": {}}},
        404: {"description": "Image ID Not Found."}
    },
    response_class=Response,
)
async def yolo_image_download(image_id: int) -> Response:
    """Trả ảnh đã được annotated"""
    try:
        return Response(content=images[image_id - 1].tobytes(), media_type="image/png")
    except IndexError:
        raise HTTPException(status_code=404, detail="Image not found")
```

This endpoint:
- Takes an image_id path parameter
- Returns the annotated image as a PNG file

3. Get Detection Information (BBox + Keypoints)

```python
@router.get(
    "/{image_id}/info",
    status_code=status.HTTP_200_OK,
    response_model=ImageDetectionsResponse,
    responses={404: {"description": "Image ID Not Found."}}
)
async def yolo_image_info(image_id: int) -> ImageDetectionsResponse:
    """Trả thông tin bbox + keypoints"""
    try:
        return ImageDetectionsResponse(
            id=image_id,
            detections=detections_list[image_id - 1]
        )
    except IndexError:
        raise HTTPException(status_code=404, detail="Image not found")
```
- Returns all detection data (bounding boxes, confidence, and keypoints)
- Uses the ImageDetectionsResponse schema for consistent output

For example Response:
```json
{
  "id": 1,
  "detections": [
    {
      "label": "person",
      "confidence": 0.97,
      "bbox": [32.5, 45.2, 180.3, 320.1],
      "keypoints": [[45.0, 60.2], [48.2, 110.3], [60.1, 160.0]]
    }
  ]
}
```

## Detectors

The detector is what will analyze our image, annotate it, and 
let us know what it found. For simplicity, we will make it callable, meaning
we will be able to run something like:

```python
x = MyClass()
x()
```

Let's dive in!

First, we have our imports (as always):

```python
# For machine learning
import torch
# For array computations
import numpy as np
# For image decoding / editing
import cv2
# For environment variables
import os
# For detecting which ML Devices we can use
import platform
# For actually using the YOLO models
from ultralytics import YOLO
```

And then we have a relatively simple constructor:

```python
class YoloPose:
    PATH        = os.environ.get("YOLO_WEIGHTS_PATH", "/Users/nguyenhongvan/Documents/Đồ án tôt nghiệp/datn-2026/notebooks/vannguyenhong/yolo11n-pose.pt")
    CONF_THRESH = float(os.environ.get("YOLO_CONF_THRESHOLD", "0.70"))

    def __init__(self, chunked: bytes = None):
        """Initializes a yolov8 detector with a binary image
        
        Arguments:
            chunked (bytes): A binary image representation
        """
        self._bytes = chunked
        self.model = self._load_model()
        self.device = self._get_device()
        self.classes = self.model.names

    def _get_device(self):
        """Gets best device for your system

        Returns:
            device (str): The device to use for YOLO for your system
        """
        if platform.system().lower() == "darwin":
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def _load_model(self):
        """Loads Yolo8 model from pytorch hub or a path on disk

        Returns:
            model (Model) - Trained Pytorch model
        """
        model = YOLO(YoloPose.PATH)
        return model
```

We are declaring a new class called `YoloPose` 
and we have two class variables:

1. `PATH` - This will be the path to a pretrained model (checkpoint file). 
            If you use the default, we will just load the pretrained one from
            torchhub
2. `CONF_THRESH` - This will be our confidence threshold for detections. For example,
                   if our confidence is 0.5, it means that our model will only show 
                   and annotate detections in an image that have a 50% or higher
                   confidence. Anything lower will be ignored.

Our `__init__` takes a single parameter, `chunked`, which is the raw binary image stream
that was delivered to the API. It then:

* loads the model using the `_load_model` fuction
* set's the most efficient device for our system (cuda/mps/cpu) for the inferences
* gets all of the supported class names for our pretrained model

Up to now, we know how to instantiate this class, but we aren't too sure how to
use it. So, let's look at its `__call__` method:

```python
    async def __call__(self):
        """This function is called when class is executed.
        It analyzes a single image passed to its constructor
        and returns the annotated image and its labels
        
        Returns:
            frame (numpy.ndarray): Frame with bounding boxes and labels ploted on it.
            labels (list(str)): The corresponding labels that were found
        """
        frame = self._get_image_from_chunked()
        results = self.score_frame(frame)
        frame, labels = self.plot_boxes(results, frame)
        return frame, set(labels)
```

By overriding `__call__`, we can run our class with the `()` syntax as discussed
above. The first thing this function does is convert the raw binary image stream
into a numpy array for ease of use. Then, we score the image, meaning that we will
look through the image and see what we can detect. If we detect anything, we will assign
labels and confidences to them! Now that we have a representation of what's in our
image, we can plot the bounding boxes on the image and then return the annotated image
and labels to the caller.

There's a few internal functions, such as:
* `_get_image_from_chunked`
* `score_frame`
* `plot_boxes`
* `class_to_label`
* `extract_detections`

So let's go through those as well to paint a complete picture.

```python
    def _get_image_from_chunked(self):
        """Loads an openCV image from the raw image bytes passed by
        the API.

        Returns: 
            img (numpy.ndarray): opencv2 image object from the raw binary
        """
        arr = np.asarray(bytearray(self._bytes), dtype=np.uint8)
        img = cv2.imdecode(arr, -1)  # 'Load it as it is'
        return img
    
    def score_frame(self, frame):
        """Scores a single image with a YoloV8 model

        Arguments:
            frame (numpy.ndarray): input frame in numpy/list/tuple format.

        Returns:
            results list(ultralytics.engine.results.Results)): Labels and Coordinates of objects detected by model in the frame.
        """
        self.model.to(self.device)
        frame = [frame]
        results = self.model(
            frame, 
            conf=YoloPose.CONF_THRESH, 
            save_conf=True
        )
        return results

    def class_to_label(self, x):
        """For a given label value, return corresponding string label.
        Arguments:
            x (int): numeric label

        Returns:   
            class (str): corresponding string label
        """
        return self.classes[int(x)]

    def extract_detections(self, results):
        detections = []
        for r in results:
            boxes = r.boxes
            keypoints = getattr(r, "keypoints", None)

            for i, box in enumerate(boxes):
                xyxy = box.xyxy[0].tolist()   # [x1, y1, x2, y2]
                conf = float(box.conf[0])
                cls  = int(box.cls[0])
                label = self.model.names[cls]

                kp_list = []
                if keypoints is not None:
                    kp_xy = keypoints.xy[i].tolist()
                    kp_list = [(float(x), float(y)) for x, y in kp_xy]

                detections.append({
                    "label": label,
                    "confidence": conf,
                    "bbox": xyxy,
                    "keypoints": kp_list
                })
        return detections

    def plot_boxes(self, results, frame):
        """
        Plot bounding boxes + skeleton keypoints for pose estimation.
        """
        labels = []
        
        for r in results:
            boxes = r.boxes
            for box in boxes:
                c = box.cls
                l = self.model.names[int(c)]
                labels.append(l)

            # lấy keypoints
            if hasattr(r, "keypoints") and r.keypoints is not None:
                for kp in r.keypoints.xy:   # xy: tọa độ keypoints
                    for x, y in kp:
                        cv2.circle(frame, (int(x), int(y)), 3, (0,255,0), -1)

        # dùng built-in plot() để vẽ khung + keypoints luôn
        frame = results[0].plot()
        return frame, labels
```

Let's go through these.

`_get_image_from_chunked` is a function that just takes our raw binary
image, converts it to a Numpy NDArray, and then returns that to the caller.

`score_frame` is a function that takes an Numpy NDArray as input and it 
passes it to our YOLO model. The YOLO model will go and run all of the 
detections on that frame. It will then return all of the results that it
found to the caller.

`class_to_label` is a function that takes an index as input. It then
searches the class labels in our model, and returns the corresponding item
for the given index to the user. Essentially, this converts an integer label
to a human readable string label.

The `extract_detections(results)` function iterates through YOLO’s prediction results and extracts key information from each bounding box, including coordinates `([x1, y1, x2, y2])`, confidence score, class label, and keypoints (if available, such as in pose estimation). All of this data is then collected into a list of dictionaries, making it easy to return in JSON format or as part of an API response.

The `plot_boxes(results, frame)` function takes both the prediction results and the original image to create a visual representation. It draws bounding boxes around each detected object, adds the corresponding class labels, and, if keypoints are present, overlays them on the image. Finally, it uses YOLO’s built-in `plot()` function to render the annotated image, returning both the updated image and the list of detected labels.

## Putting It All Together
Now, we have all of our individual components built. Let's add a simple
`main.py` which acts as our entrypoint to the system:

```python
from uvicorn import Server, Config
from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware
import os

from yolofastapi.routers import yolo

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_credentials=False,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(yolo.router)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 80))
    server = Server(Config(app, host="0.0.0.0", port=port, lifespan="on"))
    server.run()
```

All we are doing here is instantiating a new `FastAPI` app and we added our
`yolo.router` to it which has our two, predefined endpoints.

## Running and Testing
Let's give this a run and test it out!

Before you give it a run, you can checkout and install the requirements defined in the [requirements.txt in GitHub](https://github.com/NhatAnh1708/datn-2026/blob/dev/vanht/notebooks/vannguyenhong/requirements.txt). You should install python version 3.10.

Run step by step:
```shell
cd notebooks/vannguyenhong
# access virtual environment in folder notebooks/vannguyenhong
source venv/bin/activate 
uvicorn yolofastapi.main:app --reload      
```

After you install those, we can run our API:

```shell
prompt> python yolofastapi/main.py                                 
INFO:     Started server process [65385]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:80 (Press CTRL+C to quit)
```

Let's navigate over to a browser at `http://localhost/docs` and you'll see the swagger docs similar to the image below:
![swagger docs](/Users/nguyenhongvan/Documents/Đồ án tôt nghiệp/datn-2026/notebooks/vannguyenhong/images/human_pose.jpg)
