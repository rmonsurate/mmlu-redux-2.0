import sys
import os

def clean_file(filepath):
    """
    Reads a file, removes non-printable ASCII control characters, and overwrites the file.
    Keeps common whitespace like tab, newline, and carriage return.
    """
    try:
        with open(filepath, 'rb') as f:
            raw_content = f.read()
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        return

    try:
        # Try decoding with utf-8, which is standard for Python source
        content = raw_content.decode('utf-8')
    except UnicodeDecodeError:
        # If utf-8 fails, try to decode with a forgiving encoding to process anyway
        content = raw_content.decode('latin-1')
        print(f"Warning: {filepath} is not valid UTF-8. Decoded as latin-1.")

    # Allowed non-printable characters (common whitespace)
    allowed_whitespace = {'\t', '\n', '\r'}
    
    cleaned_chars = []
    removed_chars = {}

    for char in content:
        if char.isprintable() or char in allowed_whitespace:
            cleaned_chars.append(char)
        else:
            removed_chars[char] = removed_chars.get(char, 0) + 1
    
    cleaned_content = "".join(cleaned_chars)

    if removed_chars:
        print(f"Cleaning {filepath}...")
        for char, count in removed_chars.items():
            print(f"  - Removed {count} instance(s) of non-printable character U+{ord(char):04X}")
        
        try:
            with open(filepath, 'w', encoding='utf-8', newline='\n') as f:
                f.write(cleaned_content)
            print(f"Successfully cleaned {filepath}")
        except Exception as e:
            print(f"Error writing cleaned file {filepath}: {e}")

def main():
    """
    Script to find and remove non-printable characters from Python files.
    Can be run on a single file or an entire directory.
    """
    if len(sys.argv) != 2:
        print("Usage: python clean_nonprintable.py <path_to_file_or_directory>")
        sys.exit(1)

    path = sys.argv[1]

    if os.path.isfile(path):
        if path.endswith('.py'):
            clean_file(path)
        else:
            print(f"Skipping non-Python file: {path}")
    elif os.path.isdir(path):
        print(f"Scanning directory: {path}")
        for root, dirs, files in os.walk(path):
            # Exclude common virtual environment and git directories
            dirs[:] = [d for d in dirs if d not in ['venv', '.venv', 'env', '.git', '__pycache__']]
            
            for name in files:
                if name.endswith('.py'):
                    clean_file(os.path.join(root, name))
        print("Scan complete.")
    else:
        print(f"Error: Path is not a valid file or directory: {path}")
        sys.exit(1)

if __name__ == "__main__":
    main()
