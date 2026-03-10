from ultralytics import YOLO
import argparse
import cv2

def run_detection(
        source: str,
        model_path: str = 'yolo11m',
        conf: float = 0.5,
        show: bool = True,
        save: bool = False,
        output_path: str = "output.mp4",
        device: str = "cpu"
):
    """ Added By Wasiq
        Perform real-time object detection on RTSP stream or MP4 file.

        Args:
            source      : RTSP URL (e.g. "rtsp://user:pass@ip:554/stream")
                          or MP4 path / URL (e.g. "video.mp4")
            model_path  : YOLOv8 model weights (.pt file)
            conf        : Confidence threshold (0.0 – 1.0)
            show        : Display live window
            save        : Save annotated output to file
            output_path : Path for saved output video
            device      : "cpu" or "cuda"
        """
    model = YOLO(model_path)
    model.to(device)

    cap = cv2.VideoCapture(source)

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 3)

    if not cap.isOpened():
        print("Unable to load stream....")
        exit()

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Stream opened: {width}x{height} - FPS: {fps}")

    SCREEN_W, SCREEN_H = 1920, 1080  # change to your monitor resolution
    PADDING = 80  # taskbar / title-bar headroom (px)
    MAX_W = SCREEN_W - PADDING
    MAX_H = SCREEN_H - PADDING

    scale = min(MAX_W / width, MAX_H / height, 1.0)  # never upscale
    disp_w = int(width * scale)
    disp_h = int(height * scale)
    print(f"Display size: {disp_w}x{disp_h}  (scale={scale:.2f})")

    writer = None

    if save:
        codec = cv2.VideoWriter.fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, codec,fps,(width, height))
        print(f"Saving Output to: {output_path}")

    if show:
        cv2.namedWindow("YOLO Detection", cv2.WINDOW_NORMAL)  # resizable window
        cv2.resizeWindow("YOLO Detection", disp_w, disp_h)
        # centre the window on screen
        cv2.moveWindow("YOLO Detection",
                       (SCREEN_W - disp_w) // 2,
                       (SCREEN_H - disp_h) // 2)

    try:
        while True:

            ret, frame = cap.read()

            if not ret:
                print("Failed to fetch frame....")
                break

            results = model(frame, conf = conf, verbose=False)[0]
            annotated = results.plot()

            if show:
                cv2.imshow("YOLO Detection",annotated)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("Quit by User")
                break

            if writer:
                writer.write(annotated)

    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        print("Resources Released...")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO Object Detection on RTSP / MP4")
    parser.add_argument(
        "source",
        nargs="?",  # makes it optional
        #default="http://commondatastorage.googleapis.com/gtv-videos-bucket/sample/WeAreGoingOnBullrun.mp4",
        default=r"<LOCATION(URL)_OF_MEDIA_FILE>",
        help="RTSP URL or .mp4 path/URL"
    )
    parser.add_argument("--model", default="yolo11m.pt",   help="YOLO weights")
    parser.add_argument("--conf",  type=float, default=0.5,help="Confidence threshold")
    parser.add_argument("--show",  action="store_true",    default = True,help="Display live window")
    parser.add_argument("--save",  action="store_true",    default = True,help="Save annotated video")
    parser.add_argument("--out",   default="output.mp4",   help="Output file path")
    parser.add_argument("--device",default="cpu",          help="cpu / cuda")
    args = parser.parse_args()

    run_detection(
        source=args.source,
        model_path=args.model,
        conf=args.conf,
        show=args.show,
        save=args.save,
        output_path=args.out,
        device=args.device,
    )