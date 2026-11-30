# Vision-Based Conveyor Sorter

A two-camera conveyor that sorts intact parts and eight defect variants. A Python vision pipeline classifies each part and sends the routing decision to an ESP32.

**Stage** · Conveyor prototype

## System overview

```mermaid
flowchart TD
    A["Camera 1"] --> C["YOLO part localization"]
    B["Camera 2"] --> C["YOLO part localization"]
    C["YOLO part localization"] --> D["Dual-view shape and defect classification"]
    D["Dual-view shape and defect classification"] --> E["USB serial to ESP32"]
    E["USB serial to ESP32"] --> F["Belt and sorting servos"]
```

## Project notes

- The model distinguishes square, rectangular, circular, and triangular parts alongside eight defect variants.
- The dataset records 397 training pairs and 99 validation pairs. YOLO locates the part before a second model classifies the two views.
- The ESP32 controls the belt and sorting servos. The firmware includes a heartbeat check for lost communication.
