# Original pairwise generator from the 2021 paper, Appendix C.
out <- "gg_differentiation/vlgc_paper_replication"
lengths <- subset(read.csv("mb_vlgc_benchmark/dataset_hashes.csv"),regime=="variable")
stopifnot(nrow(lengths)==30L,identical(unname(tools::md5sum(
  file.path("vlgranger_test_data",lengths$filename))),lengths$md5))
RNGkind("Mersenne-Twister","Inversion","Rejection")
set.seed(2020)
seeds <- runif(15L,1000,250000)
original <- VLTimeCausality::SimpleSimulationVLtimeseries
print(packageDescription("VLTimeCausality",fields="Version"))
print(original)
con <- file(file.path(out,"series.bin"),"wb")
manifest <- list()
for (version in c("original_200","scaled")) {
  for (model in c("gaussian","ar1")) {
    for (i in seq_len(15L)) {
      length_row <- i + 15L*as.integer(model=="ar1")
      n <- if(version=="original_200") 200L else lengths$n[length_row]
      scale <- n/200
      lag <- as.integer(round(5*scale))
      start <- as.integer(round(110*scale))
      end <- as.integer(round(171*scale))-1L
      fixed <- as.integer(round(100*scale))
      for (causal in c(TRUE,FALSE)) {
        # The library overwrites Y unconditionally even when causalFlag is false.
        # Confine the control overwrite to raw index 1, which is always trimmed.
        sim <- original(n=n,lag=lag,YstFixInx=if(causal) start else 1L,
          YfnFixInx=if(causal) end else 1L,XpointFixInx=fixed,arimaFlag=model=="ar1",
          seedVal=seeds[i],expflag=FALSE,causalFlag=causal)
        stopifnot(length(sim$X)==n,length(sim$Y)==n)
        if(version=="original_200" && causal) {
          ref <- original(arimaFlag=model=="ar1",seedVal=seeds[i],expflag=FALSE,causalFlag=TRUE)
          stopifnot(identical(sim,ref))
        }
        paired <- if(causal) sim else original(n=n,lag=lag,YstFixInx=start,YfnFixInx=end,
            XpointFixInx=fixed,arimaFlag=model=="ar1",seedVal=seeds[i],expflag=FALSE,causalFlag=FALSE)
        hold <- seq.int(start-lag,end-lag)
        if(causal) stopifnot(all(sim$Y[hold]==sim$X[fixed-lag])) else {
          stopifnot(identical(paired$X,sim$X),identical(paired$Y[-hold],sim$Y[-hold]),
                    all(paired$Y[hold]==sim$X[fixed-lag]))
          set.seed(seeds[i])
          z <- matrix(rnorm(2*n),n,2,byrow=TRUE)
          expected <- rep(0,n+lag)
          for (t in seq_len(n)) expected[t+1] <- if(model=="ar1") .2*expected[t]+z[t,2] else z[t,2]
          stopifnot(identical(sim$Y,expected[-seq_len(lag)]))
        }
        writeBin(as.double(c(sim$X,sim$Y)),con,endian="little")
        name <- sprintf("%s_%s_%03d.mat",model,if(causal) "causal" else "independent",i)
        manifest[[length(manifest)+1L]] <- list(filename=name,version=version,model=model,
          dataset_num=i,actual=causal,n=n,seed_raw=seeds[i],seed=as.integer(seeds[i]),
          lag=lag,hold_start_raw=start,hold_end_raw=end,held_source_raw=fixed,
          hold_duration=end-start+1L,reference_length_file=lengths$filename[length_row])
      }
    }
  }
}
close(con)
jsonlite::write_json(manifest,file.path(out,"generator_manifest.json"),auto_unbox=TRUE,pretty=TRUE,digits=NA)
cat("Verified 30 direct causal calls and 30 independent controls per version.\n")
print(sessionInfo())
