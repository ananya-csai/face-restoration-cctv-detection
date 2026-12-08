# ChokePoint box correction guide (for Ananya)

Package: Drive `outputs/chokepoint_annot/package_v1.zip` (from notebook 06).
Tool: https://www.makesense.ai — free, runs in the browser; images are not uploaded to a server.

## Classes
- `face` (class 0): every face whose eye region is visible (frontal or side view), any size.
- `ignore` (class 1): a face you are not sure about — very small, very blurred, mostly hidden,
  or cut by the image edge. Detections there will count neither as hits nor as false detections.
- No box for the back of a head, or for a person whose face is not visible at all.
- **Reflections** (e.g. a face reflected in the glass door) and faces on posters/screens:
  label them `ignore` — not a real person in the scene, but a detector may fairly fire on them.
- A face cut by the image edge: `face` if at least the eyes and nose are visible, otherwise `ignore`.

## What to do on every image
1. **Look over the whole image first** for faces without a box (e.g. people far down the corridor).
   ChokePoint labels only one person per frame. Add a box for each missing face.
2. **Green-style draft boxes from the eyes**: keep them if they cover the face roughly from
   eyebrows/forehead to chin and cheek to cheek. Fix them if clearly too big, too small or shifted.
   Don't polish by a few pixels — consistency matters more than perfection.
3. **Extra suggestions** (from RetinaFace): delete any that are not faces; keep and fix real ones.
4. **Empty frames**: usually no box. If a person is visible, add their face.
5. Do not decide by what "a detector would find" — label what a person can see.

## makesense.ai steps (menu names may differ slightly; tell Claude if they do)
1. Unzip the package on your laptop.
2. Open makesense.ai → **Get Started** → drop the images of **one sequence** (e.g. all files
   starting `P1E_S2_C2_`) → **Object Detection**.
3. Create labels **in this order**: `face`, then `ignore` → **Start project**.
4. **Actions → Import Annotations → YOLO** → select the matching `.txt` files from `labels/`
   and `labels.txt` → Import.
5. Correct the boxes.
6. **Actions → Export Annotations → YOLO** (zip). **Export every ~30 minutes** — the browser
   does not save your work if the tab closes.
7. Upload each exported zip to Drive `outputs/chokepoint_annot/reviewed/`, named e.g.
   `P1E_S2_C2_reviewed_v1.zip`.

## Time and quality
- About 670 images; budget 4–6 hours over several sessions. Do the val sequence first
  (120 images) and send Claude 2–3 screenshots, so problems are caught early.
- Write down the date and time spent per session (needed for the paper's annotation section).
- In about a week, Claude will give you ~10% of the images again without your corrections;
  you label them a second time, and we report the agreement.
