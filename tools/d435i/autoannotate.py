from ultralytics.data.annotator import auto_annotate

auto_annotate(
    data="captures",   # folder of images
    det_model="runs/detect/runs/excavator_bucket-4/weights/best.pt",
    sam_model="sam2_b.pt",
    output_dir="captures_seg_labels",
)
