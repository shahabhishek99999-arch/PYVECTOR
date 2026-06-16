from PIL import Image
import os

def remove_white_background(input_path, output_path, tolerance=220):
    if not os.path.exists(input_path):
        print(f"Error: {input_path} not found. Please save the logo image as {input_path}.")
        return

    img = Image.open(input_path).convert("RGBA")
    data = img.getdata()

    new_data = []
    for item in data:
        # Check if pixel is white (with tolerance)
        if item[0] > tolerance and item[1] > tolerance and item[2] > tolerance:
            # Change to transparent
            new_data.append((255, 255, 255, 0))
        else:
            new_data.append(item)

    img.putdata(new_data)
    img.save(output_path, "PNG")
    print(f"Successfully processed logo! Saved to {output_path}")

if __name__ == "__main__":
    remove_white_background("logo.png", "logo_transparent.png")
