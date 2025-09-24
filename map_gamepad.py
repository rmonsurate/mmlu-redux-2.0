import pygame
import json
import time
import sys
import platform

def map_gamepad_buttons():
    """
    Interactively maps gamepad buttons and saves the mapping to a JSON file.
    """
    print("Starting gamepad mapping script...")

    try:
        pygame.init()
        pygame.joystick.init()
    except Exception as e:
        print(f"Error initializing Pygame: {e}")
        print("Please ensure Pygame is installed and your system supports it.")
        return

    joystick_count = pygame.joystick.get_count()
    if joystick_count == 0:
        print("No joysticks detected. Please connect a gamepad and try again.")
        return

    print(f"Found {joystick_count} joystick(s). Using the first one.")
    try:
        joystick = pygame.joystick.Joystick(0)
        joystick.init()
    except Exception as e:
        print(f"Error initializing joystick: {e}")
        return

    print(f"Successfully initialized: {joystick.get_name()}")
    print("\nPress the requested button on your gamepad.")
    print("Wait for the prompt before pressing the next button.")
    print("Press Ctrl+C at any time to exit.")

    button_map = {}
    buttons_to_map = {
        "A (or Cross/X on PlayStation)": "A",
        "B (or Circle/O on PlayStation)": "B",
        "X (or Square/[] on PlayStation)": "C",
        "Y (or Triangle/△ on PlayStation)": "D",
        "L1 (Left Bumper)": "L1",
        "R1 (Right Bumper)": "R1",
        "L2 (Left Trigger)": "L2",
        "R2 (Right Trigger)": "R2",
        "Select/Share": "SELECT",
        "Start/Options": "START",
        "Left Stick (L3)": "L3",
        "Right Stick (R3)": "R3",
        "D-Pad Up": "DPAD_UP",
        "D-Pad Down": "DPAD_DOWN",
        "D-Pad Left": "DPAD_LEFT",
        "D-Pad Right": "DPAD_RIGHT",
    }

    # Cooldown to prevent multiple detections for a single press
    cooldown_time = 0.5

    for prompt_text, map_key in buttons_to_map.items():
        print(f"\n>>> Press {prompt_text} <<<")
        detected = False
        start_time = time.time()
        while not detected:
            pygame.event.pump()
            current_time = time.time()

            # Check buttons
            for i in range(joystick.get_numbuttons()):
                if joystick.get_button(i):
                    if current_time - start_time > cooldown_time:
                        button_map[map_key] = i
                        print(f"  Detected button index: {i}")
                        detected = True
                        break
            if detected:
                break

            # Check D-pad (hats)
            if joystick.get_numhats() > 0:
                hat = joystick.get_hat(0)
                if map_key == "DPAD_UP" and hat[1] > 0:
                    if current_time - start_time > cooldown_time:
                        button_map[map_key] = "HAT_UP"
                        print("  Detected D-Pad Up")
                        detected = True
                elif map_key == "DPAD_DOWN" and hat[1] < 0:
                    if current_time - start_time > cooldown_time:
                        button_map[map_key] = "HAT_DOWN"
                        print("  Detected D-Pad Down")
                        detected = True
                elif map_key == "DPAD_LEFT" and hat[0] < 0:
                    if current_time - start_time > cooldown_time:
                        button_map[map_key] = "HAT_LEFT"
                        print("  Detected D-Pad Left")
                        detected = True
                elif map_key == "DPAD_RIGHT" and hat[0] > 0:
                    if current_time - start_time > cooldown_time:
                        button_map[map_key] = "HAT_RIGHT"
                        print("  Detected D-Pad Right")
                        detected = True
            if detected:
                break

            # Check Axes for L2/R2 (triggers)
            # Triggers often register as axes, usually 2 or 5 for L2/R2 on PS controllers
            # and 4/5 for Xbox triggers. We'll check for significant positive movement.
            if map_key in ["L2", "R2"]:
                for i in range(joystick.get_numaxes()):
                    axis_value = joystick.get_axis(i)
                    if axis_value > 0.8:  # Threshold for trigger press
                        if current_time - start_time > cooldown_time:
                            button_map[map_key] = f"AXIS_{i}"
                            print(f"  Detected axis index: {i} (value: {axis_value:.2f})")
                            detected = True
                            break
            if detected:
                break

            time.sleep(0.01) # Small delay to prevent busy-waiting

    output_filename = "gamepad_map.json"
    with open(output_filename, "w") as f:
        json.dump(button_map, f, indent=4)

    print(f"\nMapping complete! Saved to {output_filename}")
    print("Please share the contents of this file with me.")
    print("\n--- Mapped Buttons ---")
    for key, value in button_map.items():
        print(f"{key}: {value}")
    print("----------------------")

    pygame.quit()

if __name__ == "__main__":
    map_gamepad_buttons()
