import argparse
import sys
import numpy as np
import cv2
from watermark.config import WatermarkConfig
from watermark.embedding import embed_watermark
from watermark.extraction import extract_watermark, detect_watermark

def main():
    parser = argparse.ArgumentParser(description="Adaptive Multi-Band DCT Video/Image Watermarking Prototype")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Embed command
    parser_embed = subparsers.add_parser("embed", help="Embed a watermark into an image")
    parser_embed.add_argument("input", type=str, help="Input image path")
    parser_embed.add_argument("output", type=str, help="Output watermarked image path")
    parser_embed.add_argument("--payload", type=str, default="", help="Optional binary string payload (e.g. 10110). If empty, random payload is generated.")

    # Extract command
    parser_extract = subparsers.add_parser("extract", help="Extract a watermark from an image")
    parser_extract.add_argument("input", type=str, help="Input watermarked image path")
    parser_extract.add_argument("--length", type=int, default=128, help="Expected payload length in bits")

    # Detect command
    parser_detect = subparsers.add_parser("detect", help="Detect if a watermark is present")
    parser_detect.add_argument("input", type=str, help="Input image path")

    # Benchmark command
    parser_benchmark = subparsers.add_parser("benchmark", help="Run the benchmark suite")

    args = parser.parse_args()
    config = WatermarkConfig()

    if args.command == "embed":
        img = cv2.imread(args.input, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"Error: Could not read image at {args.input}", file=sys.stderr)
            sys.exit(1)

        if args.payload:
            payload_list = [int(b) for b in args.payload if b in ('0', '1')]
            payload = np.array(payload_list, dtype=np.uint8)
        else:
            payload = np.random.choice([0, 1], size=config.capacity_per_frame).astype(np.uint8)

        watermarked = embed_watermark(img, payload, config)
        cv2.imwrite(args.output, watermarked)
        print(f"Successfully embedded {len(payload)} bits into {args.output}")
        if not args.payload:
            print(f"Generated Payload: {''.join(map(str, payload))}")

    elif args.command == "extract":
        img = cv2.imread(args.input, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"Error: Could not read image at {args.input}", file=sys.stderr)
            sys.exit(1)

        extracted = extract_watermark(img, args.length, config)
        print(f"Extracted Payload: {''.join(map(str, extracted))}")

    elif args.command == "detect":
        img = cv2.imread(args.input, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"Error: Could not read image at {args.input}", file=sys.stderr)
            sys.exit(1)

        score = detect_watermark(img, config)
        # Using a simple heuristic threshold for detection based on the benchmark results
        # Clean images tend to have scores around ~5-15 (depending on texture),
        # Watermarked images typically score > 25.
        threshold = 20.0

        print(f"Detection Score: {score:.2f}")
        if score > threshold:
            print("Result: Watermark DETECTED.")
        else:
            print("Result: Watermark NOT detected.")

    elif args.command == "benchmark":
        # Import dynamically so we don't depend on benchmark if we just want the CLI
        import os
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from benchmark import run_benchmark
        run_benchmark()

    else:
        parser.print_help()

if __name__ == "__main__":
    main()
