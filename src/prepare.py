import pandas as pd

def prepare_data(input_path, output_path):
    df = pd.read_csv(input_path)
    # Example: drop rows with missing values
    df = df.dropna()
    df.to_csv(output_path, index=False)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    prepare_data(args.input, args.output)
