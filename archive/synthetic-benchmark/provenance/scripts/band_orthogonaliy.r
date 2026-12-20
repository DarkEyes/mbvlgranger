# Simple Orthogonality Test - Fixed Version
library(signal)
library(R.matlab)

# Configuration
fs <- 250
band_low <- c(1, 25)
band_high <- c(26, 50)

butter_low <- butter(4, band_low / (fs/2), type="pass")
butter_high <- butter(4, band_high / (fs/2), type="pass")

# Data directory
dataset_dir <- "vlgranger_test_data"  # SAME AS YOUR WORKING SCRIPT
mat_files <- sort(list.files(dataset_dir, pattern="\\.mat$", full.names=TRUE))

cat(sprintf("Found %d files\n", length(mat_files)))

# Storage
results <- data.frame(
  Filename = character(),
  Signal = character(),
  Inner_Product = numeric(),
  Normalized_IP = numeric(),
  Correlation = numeric(),
  Angle_Deg = numeric(),
  stringsAsFactors = FALSE
)

# Process each file
for (i in seq_along(mat_files)) {
  if (i %% 50 == 1) {
    cat(sprintf("Processing file %d/%d\n", i, length(mat_files)))
  }
  
  tryCatch({
    # Load file (SAME AS YOUR WORKING SCRIPT)
    mat_data <- readMat(mat_files[i])
    
    # Extract data (SAME STRUCTURE AS YOUR SCRIPT)
    X <- as.vector(mat_data$x)
    Y <- as.vector(mat_data$y)
    
    # Check if data is valid
    if (length(X) < 100 || length(Y) < 100) {
      next
    }
    
    # Filter X
    X_low <- filtfilt(butter_low, X)
    X_high <- filtfilt(butter_high, X)
    
    # Filter Y
    Y_low <- filtfilt(butter_low, Y)
    Y_high <- filtfilt(butter_high, Y)
    
    # Test X orthogonality
    if (sum(X_low^2) > 0 && sum(X_high^2) > 0) {
      ip_X <- sum(X_low * X_high)
      norm_X <- ip_X / (sqrt(sum(X_low^2)) * sqrt(sum(X_high^2)))
      corr_X <- cor(X_low, X_high)
      angle_X <- acos(pmin(pmax(abs(norm_X), 0), 1)) * 180 / pi
      
      results <- rbind(results, data.frame(
        Filename = basename(mat_files[i]),
        Signal = "X",
        Inner_Product = ip_X,
        Normalized_IP = norm_X,
        Correlation = corr_X,
        Angle_Deg = angle_X
      ))
    }
    
    # Test Y orthogonality
    if (sum(Y_low^2) > 0 && sum(Y_high^2) > 0) {
      ip_Y <- sum(Y_low * Y_high)
      norm_Y <- ip_Y / (sqrt(sum(Y_low^2)) * sqrt(sum(Y_high^2)))
      corr_Y <- cor(Y_low, Y_high)
      angle_Y <- acos(pmin(pmax(abs(norm_Y), 0), 1)) * 180 / pi
      
      results <- rbind(results, data.frame(
        Filename = basename(mat_files[i]),
        Signal = "Y",
        Inner_Product = ip_Y,
        Normalized_IP = norm_Y,
        Correlation = corr_Y,
        Angle_Deg = angle_Y
      ))
    }
    
  }, error = function(e) {
    cat(sprintf("Error in file %d: %s\n", i, e$message))
  })
}

# Summary
cat("\n=== SUMMARY ===\n")
cat(sprintf("Total valid measurements: %d\n\n", nrow(results)))

cat(sprintf("Normalized Inner Product: %.4f ± %.4f\n", 
            mean(abs(results$Normalized_IP)), sd(abs(results$Normalized_IP))))
cat(sprintf("Pearson Correlation:      %.4f ± %.4f\n",
            mean(abs(results$Correlation)), sd(abs(results$Correlation))))
cat(sprintf("Angle:                    %.2f° ± %.2f° (90° = orthogonal)\n",
            mean(results$Angle_Deg), sd(results$Angle_Deg)))

# Interpretation
mean_corr <- mean(abs(results$Correlation))
cat("\n=== INTERPRETATION ===\n")
if (mean_corr < 0.1) {
  cat("✓ EXCELLENT: Correlation < 0.1\n")
  cat("  RECOMMENDATION: Include in paper\n")
} else if (mean_corr < 0.3) {
  cat("⚠ ACCEPTABLE: Correlation < 0.3\n")
  cat("  RECOMMENDATION: Mention with Brown's method\n")
} else {
  cat("✗ POOR: Correlation > 0.3\n")
  cat("  RECOMMENDATION: Needs attention\n")
}

# Save
write.csv(results, "orthogonality_results_fixed.csv", row.names=FALSE)
cat("\nSaved to: orthogonality_results_fixed.csv\n")