from ultralytics import YOLO

def main():
    print("Loading model...")
    model = YOLO("best_cocacola.pt")
    print(f"Model classes: {model.names}")
    print("Done checking model.")

if __name__ == '__main__':
    main()
