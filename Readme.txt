Open CV library is used to extract frames from URL
Ultralytics library contains YOLO and its models for object detection

~ YOLO (You Only Look Once):
- Real time object detection algorithm
- Leverages on single regression problem
- Operates on Single CNN rather than traditional R-CNN that scans the image multiple times
- Single CNN scans Image in One go

~ YOLO Working:
- Image division into S x S Grid
- Each Grid has:
    - Bounding Boxes
        - Coordinates of detected object (x,y,width,height)
    - Confidence Scores:
        - Probability of Box containing the object
    - Class Probabilities:
        - Object match probability with class

- Script Developed By Wasiq Fayyaz
- Senior Software Engineer
- Nayatel, Pakistan