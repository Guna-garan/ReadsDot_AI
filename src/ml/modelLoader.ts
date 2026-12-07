/**
 * ML Model Loader
 * 
 * Loads YOLO ONNX model for Braille detection using onnxruntime-web.
 * Place your .onnx model file in /public/models/
 * 
 * Usage:
 *   import { loadModel } from '@/ml/modelLoader';
 *   const session = await loadModel('/models/yolov8n-braille.onnx');
 */
import * as ort from 'onnxruntime-web';

// Set path for ONNX Runtime WebAssembly binaries
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/';

export interface ModelSession {
  run: (input: Float32Array, width: number, height: number) => Promise<Detection[]>;
  dispose: () => void;
}

export interface Detection {
  x: number;
  y: number;
  width: number;
  height: number;
  confidence: number;
  classId: number;
  label: string;
}

/**
 * Loads an ONNX model from the given path using ONNX Runtime Web.
 */
export async function loadModel(modelPath: string): Promise<ModelSession> {
  console.log(`[ModelLoader] Loading model from: ${modelPath}`);

  try {
    // Create an InferenceSession using the specified WebAssembly execution provider
    const session = await ort.InferenceSession.create(modelPath, {
      executionProviders: ['wasm'],
    });

    console.log('[ModelLoader] ONNX Runtime session created successfully.');

    return {
      run: async (input: Float32Array, width: number, height: number) => {
        try {
          // YOLOv8 expects an input format of [batch_size, channels, height, width] -> [1, 3, height, width]
          const tensor = new ort.Tensor('float32', input, [1, 3, height, width]);

          const feeds: Record<string, ort.Tensor> = {};
          feeds[session.inputNames[0]] = tensor;

          const results = await session.run(feeds);
          const outputName = session.outputNames[0];
          const result = results[outputName];

          // Assume YOLOv8 output shape [1, 4+num_classes, num_boxes]
          const data = result.data as Float32Array;
          const numDimensions = result.dims[1];
          const numBoxes = result.dims[2];

          const detections: Detection[] = [];
          const confidenceThreshold = 0.25; // Balanced: catches all real dots without too many false positives

          // Parse YOLOv8 outputs 
          for (let i = 0; i < numBoxes; i++) {
            let maxClassScore = 0;
            let classId = -1;

            // Dimensions 0-3 are box coords (x_center, y_center, width, height)
            for (let c = 4; c < numDimensions; c++) {
              const score = data[c * numBoxes + i];
              if (score > maxClassScore) {
                maxClassScore = score;
                classId = c - 4;
              }
            }

            if (maxClassScore > confidenceThreshold) {
              const xCenter = data[0 * numBoxes + i];
              const yCenter = data[1 * numBoxes + i];
              const w = data[2 * numBoxes + i];
              const h = data[3 * numBoxes + i];

              detections.push({
                x: xCenter - w / 2,
                y: yCenter - h / 2,
                width: w,
                height: h,
                confidence: maxClassScore,
                classId,
                label: `class_${classId}`
              });
            }
          }

          // Apply Non-Maximum Suppression (NMS)
          return nms(detections, 0.45);
        } catch (error) {
          console.error('[ModelLoader] Inference error:', error);
          return [];
        }
      },
      dispose: () => {
        console.log('[ModelLoader] Releasing session');
        try {
          // @ts-ignore
          if (typeof session.release === 'function') session.release();
        } catch (e) {
          // Ignore release errors
        }
      },
    };
  } catch (err) {
    console.error(`[ModelLoader] Failed to load ONNX model at ${modelPath}:`, err);
    throw err;
  }
}

/**
 * Standard NMS algorithm to filter out highly overlapping boxes.
 */
function nms(boxes: Detection[], iouThreshold: number): Detection[] {
  if (boxes.length === 0) return [];

  // Sort by confidence descending
  const sorted = boxes.sort((a, b) => b.confidence - a.confidence);
  const selected: Detection[] = [];
  const active = new Array(sorted.length).fill(true);

  for (let i = 0; i < sorted.length; i++) {
    if (!active[i]) continue;

    selected.push(sorted[i]);

    for (let j = i + 1; j < sorted.length; j++) {
      if (!active[j]) continue;

      const iouValue = boxIoU(sorted[i], sorted[j]);
      if (iouValue > iouThreshold) {
        active[j] = false;
      }
    }
  }

  return selected;
}

function boxIoU(a: Detection, b: Detection): number {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.width, b.x + b.width);
  const y2 = Math.min(a.y + a.height, b.y + b.height);

  const intersectionWidth = Math.max(0, x2 - x1);
  const intersectionHeight = Math.max(0, y2 - y1);
  const intersectionArea = intersectionWidth * intersectionHeight;

  if (intersectionArea === 0) return 0;

  const areaA = a.width * a.height;
  const areaB = b.width * b.height;
  const unionArea = areaA + areaB - intersectionArea;

  return intersectionArea / unionArea;
}

export default loadModel;
