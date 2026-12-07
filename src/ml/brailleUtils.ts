/**
 * Braille processing utilities for the DotNeuralNet YOLOv8 model.
 *
 * The DotNeuralNet model outputs class IDs where:
 * - Each class ID (0–63) corresponds to a 6-bit binary string (class name in yolo.yaml)
 * - The bits map to Braille dot positions: bit5=Dot1, bit4=Dot2, bit3=Dot3, bit2=Dot4, bit1=Dot5, bit0=Dot6
 * - This is the same as the standard alphabet_map.json encoding
 *
 * DIRECT LOOKUP TABLE approach (bypasses Braille Unicode intermediate step to avoid ambiguity):
 * Derived from alphabet_map.json + braille_map.json in DotNeuralNet
 */

export interface BBox {
  x: number;
  y: number;
  w: number;
  h: number;
  confidence: number;
  classId: number;
}

/**
 * Direct mapping from DotNeuralNet class ID to English character.
 * Built by cross-referencing alphabet_map.json and yolo.yaml class names.
 * Class ID = integer(binary_string), e.g. "110010" -> 50 -> 'h'
 */
export const CLASS_ID_TO_CHAR: Record<number, string> = {
  // Lowercase letters
  32: 'a',  // 100000
  48: 'b',  // 110000
  36: 'c',  // 100100
  38: 'd',  // 100110
  34: 'e',  // 100010
  52: 'f',  // 110100
  54: 'g',  // 110110
  50: 'h',  // 110010
  20: 'i',  // 010100
  22: 'j',  // 010110
  40: 'k',  // 101000
  56: 'l',  // 111000
  44: 'm',  // 101100
  46: 'n',  // 101110
  42: 'o',  // 101010
  60: 'p',  // 111100
  62: 'q',  // 111110
  58: 'r',  // 111010
  28: 's',  // 011100
  30: 't',  // 011110
  41: 'u',  // 101001
  57: 'v',  // 111001
  23: 'w',  // 010111
  45: 'x',  // 101101
  47: 'y',  // 101111
  43: 'z',  // 101011
  0: ' ',  // 000000 (space/null)
};

/**
 * Mirror a class ID (swap columns: dots 1,2,3 <-> dots 4,5,6).
 * Used when the camera is horizontally mirrored.
 * In the 6-bit encoding (MSB=Dot1): swap top 3 bits with bottom 3 bits.
 */
export function mirrorClassId(classId: number): number {
  const top = (classId >> 3) & 0b111;    // bits for dots 1,2,3
  const bottom = classId & 0b111;         // bits for dots 4,5,6
  return (bottom << 3) | top;
}

/**
 * Preprocesses an image from a canvas or video element into the Float32Array
 * format required by YOLOv8 ONNX (CHW format, normalized to [0, 1]).
 */
export async function preprocess(
  source: HTMLCanvasElement | HTMLVideoElement | HTMLImageElement,
  targetWidth: number,
  targetHeight: number,
  mirrored: boolean = false
): Promise<Float32Array> {
  const canvas = document.createElement('canvas');
  canvas.width = targetWidth;
  canvas.height = targetHeight;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Could not get canvas context');

  if (mirrored) {
    ctx.translate(targetWidth, 0);
    ctx.scale(-1, 1);
  }

  ctx.drawImage(source, 0, 0, targetWidth, targetHeight);
  const imageData = ctx.getImageData(0, 0, targetWidth, targetHeight);
  const { data } = imageData;

  const float32Data = new Float32Array(3 * targetWidth * targetHeight);

  // CHW format: R...R G...G B...B
  for (let i = 0; i < targetWidth * targetHeight; i++) {
    float32Data[i] = data[i * 4] / 255.0;
    float32Data[i + targetWidth * targetHeight] = data[i * 4 + 1] / 255.0;
    float32Data[i + 2 * targetWidth * targetHeight] = data[i * 4 + 2] / 255.0;
  }

  return float32Data;
}

/**
 * Converts a class ID to an English character.
 * Optionally mirrors the class ID first (for mirrored camera feeds).
 */
export function classIdToChar(classId: number, mirrored: boolean = false): string {
  const id = mirrored ? mirrorClassId(classId) : classId;
  return CLASS_ID_TO_CHAR[id] ?? '';
}

/**
 * Legacy function kept for compatibility.
 * Converts classId to Unicode Braille, then maps to English.
 */
export function classIdToBraille(classId: number): string {
  let offset = 0;
  if ((classId >> 5) & 1) offset |= 1;
  if ((classId >> 4) & 1) offset |= 2;
  if ((classId >> 3) & 1) offset |= 4;
  if ((classId >> 2) & 1) offset |= 8;
  if ((classId >> 1) & 1) offset |= 16;
  if ((classId >> 0) & 1) offset |= 32;
  return String.fromCharCode(0x2800 + offset);
}

export const BRAILLE_TO_ENGLISH: Record<string, string> = {
  '\u2801': 'a', '\u2803': 'b', '\u2809': 'c', '\u2819': 'd', '\u2811': 'e',
  '\u280b': 'f', '\u281b': 'g', '\u2813': 'h', '\u280a': 'i', '\u281a': 'j',
  '\u2805': 'k', '\u2807': 'l', '\u280d': 'm', '\u281d': 'n', '\u2815': 'o',
  '\u280f': 'p', '\u281f': 'q', '\u2817': 'r', '\u280e': 's', '\u281e': 't',
  '\u2825': 'u', '\u2827': 'v', '\u283a': 'w', '\u282d': 'x', '\u283d': 'y',
  '\u2835': 'z', '\u2800': ' ',
};

export function translateBrailleToEnglish(brailleStr: string): string {
  if (!brailleStr) return '';
  let result = '';
  for (const char of brailleStr) {
    result += BRAILLE_TO_ENGLISH[char] ?? '';
  }
  return result;
}

export function flipBrailleCharacter(char: string): string {
  const code = char.charCodeAt(0) - 0x2800;
  if (code < 0 || code > 63) return char;
  let flipped = 0;
  if (code & 1) flipped |= 8;
  if (code & 2) flipped |= 16;
  if (code & 4) flipped |= 32;
  if (code & 8) flipped |= 1;
  if (code & 16) flipped |= 2;
  if (code & 32) flipped |= 4;
  return String.fromCharCode(0x2800 + flipped);
}

/**
 * English letter → Unicode Braille character map.
 * Standard Grade 1 Braille alphabet.
 */
export const ENGLISH_TO_BRAILLE: Record<string, string> = {
  'a': '\u2801', 'b': '\u2803', 'c': '\u2809', 'd': '\u2819', 'e': '\u2811',
  'f': '\u280b', 'g': '\u281b', 'h': '\u2813', 'i': '\u280a', 'j': '\u281a',
  'k': '\u2805', 'l': '\u2807', 'm': '\u280d', 'n': '\u281d', 'o': '\u2815',
  'p': '\u280f', 'q': '\u281f', 'r': '\u2817', 's': '\u280e', 't': '\u281e',
  'u': '\u2825', 'v': '\u2827', 'w': '\u283a', 'x': '\u282d', 'y': '\u283d',
  'z': '\u2835', ' ': '\u2800',
  // digits (number indicator prefix would be needed in real Grade 1, but
  // here we use the simple letter-based digit pattern for display)
  '0': '\u281a', '1': '\u2801', '2': '\u2803', '3': '\u2809', '4': '\u2819',
  '5': '\u2811', '6': '\u280b', '7': '\u281b', '8': '\u2813', '9': '\u280a',
};

/**
 * Converts an English string to Unicode Braille.
 * Unknown characters are passed through unchanged.
 */
export function englishToBraille(text: string): string {
  return text
    .toLowerCase()
    .split('')
    .map(ch => ENGLISH_TO_BRAILLE[ch] ?? ch)
    .join('');
}
