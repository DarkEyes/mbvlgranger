# Independently evaluate the order-selection expression in the installed package.
out <- "gg_differentiation/vlgc_auto_order"
input <- read.csv("gg_differentiation/vlgc_paper_replication/dataset_hashes.csv")
native <- VLTimeCausality::VLGrangerFunc
print(native)
result <- lapply(seq_len(nrow(input)),function(i) {
  row <- input[i,]
  mat <- R.matlab::readMat(row$path)
  x <- as.vector(mat$x); y <- as.vector(mat$y)
  do.call(rbind,lapply(c(.1,.2,.3,.4),function(fraction) {
    horizon <- as.integer(round(fraction*row$n))
    ccf <- stats::ccf(y,x,lag.max=horizon,plot=FALSE)
    peak <- which.max(abs(ccf$acf))-(horizon+1L)
    data.frame(version=row$version,filename=row$filename,max_lag=horizon,
               native_ccf_peak=peak,native_order=max(1L,peak))
  }))
})
write.csv(do.call(rbind,result),file.path(out,"r_selected_orders.csv"),row.names=FALSE)
