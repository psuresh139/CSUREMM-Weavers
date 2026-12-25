args <- commandArgs(trailingOnly=TRUE); out <- args[1]
suppressPackageStartupMessages({library(glmmTMB);library(jsonlite)})
set.seed(1742);rho <- .65;rows <- list()
for(bird in 1:100){persistent <- rnorm(1,0,.4);process <- numeric(12);process[1] <- rnorm(1,0,.6)
 for(w in 2:12)process[w] <- rho*process[w-1]+rnorm(1,0,.6*sqrt(1-rho^2))
 for(w in setdiff(1:12,4))for(period in 1:2)rows[[length(rows)+1]] <- data.frame(bird=bird,week=w,period=period,y=persistent+process[w]+rnorm(1,0,.3))}
d <- do.call(rbind,rows);d$bird <- factor(d$bird);d$week <- factor(d$week,levels=1:12)
d$coordinate <- numFactor(as.integer(as.character(d$week)))
f <- glmmTMB(y~(1|bird)+ou(coordinate+0|bird),data=d,control=glmmTMBControl(optCtrl=list(iter.max=1000,eval.max=1500)))
v <- VarCorr(f)$cond[[2]];estimated <- attr(v,'correlation')[1,2]
# Observed coordinate levels are 1,2,3,5,...: third/fourth columns are two weeks apart.
gap_ok <- nrow(v)==11 && abs(attr(v,'correlation')[3,4]-estimated^2)<1e-8
recovery <- abs(estimated-rho)<.15
passed <- isTRUE(f$sdr$pdHess)&&f$fit$convergence==0&&gap_ok&&recovery
write_json(list(passed=passed,synthetic=TRUE,true_rho=rho,estimated_rho=estimated,
 retained_week_levels=nrow(v),missing_week=4,gap_covariance_correct=gap_ok,
 interpretation='Fixed-seed structure/recovery sanity check; not full repeated-simulation calibration'),
 file.path(out,'temporal_synthetic_gate.json'),pretty=TRUE,auto_unbox=TRUE)
if(!passed)stop('Synthetic temporal structure/recovery failed')
