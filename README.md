# Vision-Based Conveyor Sorter

A two-camera conveyor that sorts intact parts and eight defect variants. A Python vision pipeline classifies each part and sends the routing decision to an ESP32.

![CAD examples of the four intact test shapes and eight defect variants](assets/project.webp)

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

## Pin assignments

| Board | Signal | Pin | Notes |
| --- | --- | --- | --- |
| ESP32 DevKit | PCA9685 SDA | GPIO21 | I²C data. PWM controller address 0x40. |
| ESP32 DevKit | PCA9685 SCL | GPIO22 | I²C clock. |
| ESP32 DevKit | L298N IN1 | GPIO26 | Motor direction input. This revision uses the driver-enable jumper. |
| ESP32 DevKit | L298N IN2 | GPIO25 | Motor direction input. |
| PCA9685 | Square pusher | Channel 0 | PCA9685 output channel, separate from ESP32 GPIO numbering. |
| PCA9685 | Round pusher | Channel 1 | Labeled CYLINDER in firmware. |
| PCA9685 | Rectangle pusher | Channel 2 | PCA9685 output channel. |
| PCA9685 | Triangle pusher | Channel 3 | PCA9685 output channel. |

## Setup and verification

1. Build the ESP32 firmware with the included PlatformIO configuration. Locate the two cameras and have their identities verified before operating the belt.
2. Run the host vision and classification pipeline against saved paired images first. Check the four accepted geometries and defect variants before enabling outputs.
3. Verify ESP32 communication and the pusher mapping on a stationary bench with the belt motor isolated. Reconnect drive hardware only after confirming travel clearance, stop behavior, and the heartbeat timeout.

## Configuration notes

- Pin reference: src/main.cpp, SHA-256 prefix 2868d7c3c4cc, with platformio.ini 64785a318575. Serial is configured at 115200 baud.
- The host inference script and model artifacts belong to a separate local workflow. Firmware alone does not run the sorter.

## Source files

- [source/firmware/platformio.ini](source/firmware/platformio.ini)
- [source/firmware/src/main.cpp](source/firmware/src/main.cpp)
