# Open the timing log file in read mode
with open("deserialization_times_ms.txt", "r") as f:
    lines = f.readlines()

# Convert lines to floats, skipping the first 2 header/warmup lines
values = [float(line.strip()) for line in lines[2:] if line.strip()]

if values:
    n = len(values)
    avg = sum(values) / n
    max_val = max(values)
    min_val = min(values)

    # Deviations from the mean
    diff_upper = max_val - avg  # How far the maximum peak is above the mean
    diff_lower = avg - min_val  # How far the minimum peak is below the mean
    max_dev = max(diff_upper, diff_lower)
    max_dev_pct = (max_dev / avg) * 100

    print(f"Total injections analyzed: {n}")
    print(f"Mean timing: {avg:.2f} ms")
    print(f"Min timing: {min_val:.2f} ms | Max timing: {max_val:.2f} ms")
    print("-" * 50)
    print(
        f"Max upper deviation (Max - Mean): +{diff_upper:.2f} ms (+{(diff_upper / avg) * 100:.2f}%)"
    )
    print(
        f"Max lower deviation (Mean - Min): -{diff_lower:.2f} ms (-{(diff_lower / avg) * 100:.2f}%)"
    )
    print(
        f"Maximum Absolute Variation: {max_dev:.2f} ms ({max_dev_pct:.2f}% of mean)"
    )