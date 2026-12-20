# Independent reference checks against R vars, audited BC, and grangers curves.
args <- commandArgs(trailingOnly = TRUE)
root <- args[1]
frequency <- (1:49) / 100
alpha <- .05
for (expr in parse("granger_geweke_bc_audit/run.R")) {
  if (is.call(expr) && identical(expr[[1L]], as.name("<-")) &&
      as.character(expr[[2L]])[1] %in% c("restriction_basis", "test_equation")) eval(expr)
}
x <- read.csv(file.path(root, "input.csv"))
grid <- read.csv(file.path(root, "frequency.csv"))$cycles_per_sample
answer <- list()
for (p in c(8L, 19L, 32L)) {
  for (direction in c("forward","reverse")) {
    d <- if (direction == "forward") x else data.frame(x = x$y, y = x$x)
    v <- vars::VAR(d, p = p, type = "const")
    reduced <- lm(y ~ ., data = as.data.frame(v$datamat[,c("y", paste0("y.l", seq_len(p)))]))
    full <- v$varresult$y
    gc <- log(sum(residuals(reduced)^2) / sum(residuals(full)^2))
    bc <- test_equation(full, p)
    A <- vars::Acoef(v)
    S <- summary(v)$covres
    af <- c(1, 0, 0, 1) - vapply(A, function(a) as.vector(a), numeric(4)) %*%
      exp(-2i * pi * outer(seq_along(A), grid))
    h21 <- -af[2, ]
    h22 <- af[1, ]
    added <- Mod(h21)^2 * (S[1,1] - S[1,2]^2 / S[2,2])
    intrinsic <- Mod(h22 + h21 * S[1,2] / S[2,2])^2 * S[2,2]
    spectra <- log1p(added/intrinsic)
    if (p == 19L) {
      native <- grangers::Granger.unconditional(d$x, d$y, ic.chosen="SC", max.lag=p,
                                                type.chosen="const", p=p, plot=FALSE)
      aff <- c(1, 0, 0, 1) - vapply(A, function(a) as.vector(a), numeric(4)) %*%
        exp(-2i*pi*outer(seq_along(A),native$frequency))
      hx <- -aff[2, ]; hy <- aff[1, ]
      native_ref <- log1p(Mod(hx)^2*S[1,1]/(Mod(hy+hx*S[1,2]/S[2,2])^2*S[2,2]))
      stopifnot(max(abs(native_ref - native$Unconditional_causality_x.to.y)) < 1e-10)
    }
    suffix <- paste(p, direction, sep="_")
    write.csv(data.frame(p=p, direction=direction, frequency=grid, gg=spectra, gc=gc),
              file.path(root,paste0("R_spectrum_",suffix,".csv")),row.names=FALSE)
    write.csv(bc,file.path(root,paste0("R_BC_",suffix,".csv")),row.names=FALSE)
    answer[[suffix]] <- max(bc$abs_f_difference)
  }
}
print(unlist(answer))
print(sessionInfo())
