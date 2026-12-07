# ReadsDot AI

ReadsDot AI is a browser-based accessibility platform for detecting, translating, converting, and learning Grade-1 Braille. It combines a YOLOv8 ONNX model with React and ONNX Runtime Web to provide camera-based Braille detection and text conversion without sending captured images to a server.

## Overview

The application provides:

- Real-time Braille detection through a device camera
- Full-page Braille image scanning and text extraction
- English text to Unicode Braille conversion
- Braille to English translation
- An interactive Braille alphabet reference
- A quiz-based learning experience
- A two-way conversation interface with browser speech synthesis
- PDF export for scanned documents and JSON export for converted text

Inference runs locally in the browser after the ONNX model and runtime assets are available.

## Application Features

### Camera Translation

The live translator captures frames at regular intervals, detects Braille character patterns, sorts detections into lines, and stabilizes the result across multiple frames. It includes:

- Preview and AI mirroring controls
- Detection bounding boxes and character labels
- Raw, stabilized, and dictionary-corrected text states
- Browser text-to-speech output
- A detection log for adding translated sections

### Document Scan

The document scan page accepts an uploaded image, runs it through the ONNX model, translates detected classes into English text, and exports the result as a PDF.

### Text and Learning Tools

- **Text to Braille:** Converts supported Grade-1 characters into visual dot cells and Unicode Braille.
- **Conversation:** Displays both text and Braille representations and provides speech playback.
- **Learn:** Supports alphabet exploration and a randomized letter quiz.

## Technology Stack

| Area | Technology |
| --- | --- |
| Frontend | React 18, TypeScript |
| Build tool | Vite 7 |
| Styling | Tailwind CSS, shadcn/ui |
| Routing | React Router |
| ML runtime | ONNX Runtime Web |
| Detection model | YOLOv8 exported to ONNX |
| Camera | react-webcam |
| UI effects | Framer Motion |
| PDF export | jsPDF |
| Testing | Vitest, Testing Library |
| Code quality | ESLint |

## Project Structure

```text
readsdot_AI/
├── public/
│   └── models/
│       └── yolov8n-braille.onnx   # Browser-ready detection model
├── src/
│   ├── components/                # Reusable UI and Braille components
│   ├── hooks/                     # Application hooks
│   ├── lib/
│   │   └── brailleMap.ts          # Grade-1 character and dot mappings
│   ├── ml/
│   │   ├── brailleUtils.ts        # Preprocessing and Braille mappings
│   │   ├── modelLoader.ts         # ONNX session and YOLO output parsing
│   │   ├── detector.ts            # Detection utility module
│   │   └── preprocess.ts          # Preprocessing utilities
│   ├── pages/                     # Application routes
│   └── test/                      # Vitest setup and tests
├── DotNeuralNet/
│   ├── src/                       # Training, dataset, inference, and utility scripts
│   └── weights/
│       └── yolov8_braille.pt      # PyTorch/YOLO source weight file
├── convert_dotneuralnet.py        # Exports the PyTorch weights to ONNX
├── package.json
└── vite.config.ts
```

## Prerequisites

For the web application:

- Node.js 18 or newer
- npm or Bun
- A modern browser with WebAssembly and camera support
- Camera permission for live translation

Camera access is generally available on `localhost` or HTTPS origins. The deployment origin must support secure browser APIs.

For Python model conversion or training:

- Python 3
- PyTorch and Ultralytics
- Additional dependencies required by the scripts in `DotNeuralNet/src`

A Python dependency manifest is not currently included, so install training and conversion packages explicitly based on the scripts being used.

## Installation

### Using npm

```bash
npm install
npm run dev
```

### Using Bun

```bash
bun install
bun run dev
```

The Vite development server is configured to run on port `8080`.

Open:

```text
http://localhost:8080
```

## Available Commands

| Command | Description |
| --- | --- |
| `npm run dev` | Start the development server |
| `npm run build` | Create a production build in `dist/` |
| `npm run preview` | Preview the production build locally |
| `npm run lint` | Run ESLint |
| `npm run test` | Run the Vitest suite once |
| `npm run test:watch` | Run tests in watch mode |

## Production Build

```bash
npm run build
npm run preview
```

Deploy the generated `dist/` directory to a static host that supports browser routing. Because the application uses React Router paths such as `/translate` and `/learn`, configure the host to rewrite unknown routes to `index.html`.

## Model Details

Place the browser-ready ONNX model at:

```text
public/models/yolov8n-braille.onnx
```

The browser loads:

```text
/models/yolov8n-braille.onnx
```

The model uses ONNX Runtime Web with the WebAssembly execution provider. Input images are resized to `640 x 640`, converted to CHW float format, normalized, and passed to the YOLOv8 session.

Model outputs are parsed as `[1, 4 + number_of_classes, number_of_boxes]`. Detection results are confidence-filtered and passed through non-maximum suppression. The live translator also uses spatial sorting, frame buffering, medoid selection, and edit-distance spell correction to reduce unstable detections.

### Translation Pipeline

1. **Raw** — Per-frame YOLOv8 detections are sorted into reading lines and processed to detect spaces between Braille characters.
2. **Stabilised** — The readings from the last 10 frames are compared, and the medoid—the reading with the smallest total edit distance from the others—is selected as the most consistent result.
3. **Corrected** — Levenshtein edit-distance correction compares words against an English word dictionary and replaces likely misdetections while preserving existing dictionary words.

The pipeline therefore presents a raw model reading, a temporally stabilised reading, and a final dictionary-corrected reading. This is especially useful for filtering isolated false detections and camera noise across consecutive frames.

### Exporting the ONNX Model

The source weights are located in `DotNeuralNet/weights/yolov8_braille.pt`. To export them to the model path used by the web application, install Ultralytics and run:

```bash
python convert_dotneuralnet.py
```

The script expects the export to create:

```text
DotNeuralNet/weights/yolov8_braille.onnx
```

It then moves the exported model to `public/models/yolov8n-braille.onnx`.

## Routes

| Route | Page |
| --- | --- |
| `/` | Home |
| `/translate` | Live camera translation |
| `/text-to-braille` | Text-to-Braille converter |
| `/conversation` | Two-way conversation |
| `/learn` | Alphabet and quiz |
| `/scan` | Full-page document scan |

## Privacy and Processing

Captured images are processed through the browser's canvas APIs and ONNX Runtime session. The application does not implement an image upload or backend inference service. Display text and learning interactions are handled locally.

The ONNX Runtime WebAssembly binaries are configured to load from jsDelivr, so an initial network connection may be required to retrieve runtime assets unless they are cached or otherwise served locally.

## Testing

The project includes a Vitest configuration and an initial test setup. Run:

```bash
npm run test
```

Browser-based ML accuracy and translation quality should be validated with representative images, lighting conditions, page orientations, and device cameras before production use.

## Known Limitations

- Results depend on image quality, dot contrast, camera angle, and model coverage.
- Translation mappings cover English Grade-1 Braille patterns and common punctuation.
- Full contracted/Grade-2 Braille semantics are not comprehensively implemented.
- Detection is not a replacement for assistive reading tools reviewed by accessibility professionals.
- Live camera, PDF generation, and speech features require browser API support.
- The model may misclassify damaged, low-resolution, or heavily stylized Braille content.

## Contributing

Contributions should be focused and reproducible:

1. Create a branch from the latest project state.
2. Preserve existing component and route conventions.
3. Add or update focused tests for behavioral changes.
4. Run lint, tests, and a production build before submitting.
5. Document model or mapping changes clearly.
