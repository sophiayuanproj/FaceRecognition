# Try the mirrored recognizer

This optional USB camera mode flips the detected 96 × 96 face crop horizontally and runs one pass of the registered model. The camera, detector, five-person gallery and acceptance threshold match the primary test. It prints the actual on-board name or rejection for each new frame.

1. Follow the [registered camera setup](../README.md) to install the model and host dependencies. A previously provisioned Nicla is ready to use.
2. Stop capture and disconnect the ordinary or registered dashboard before running this tool. Use `python -m serial.tools.list_ports -v` to locate the Nicla.
3. Run `python capture.py --port <Nicla serial port> --frames 3` from this directory. Replace the argument with a macOS USB modem device or a Windows COM port.

The command checks for a complete inference and verifies the crop orientation against a checksum computed on the board before mirroring. It keeps pictures in memory and restores the normal camera application when finished. Running it leaves the board’s startup policy and saved gallery intact.
