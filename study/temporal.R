args <- commandArgs(trailingOnly=TRUE); input <- args[1]; out <- args[2]
suppressPackageStartupMessages({library(glmmTMB);library(jsonlite)})
d <- read.csv(input); d <- d[tolower(as.character(d$eligible))=='true',]
d$individual <- factor(d$individual);d$individual_season <- interaction(d$individual,d$year,drop=TRUE)
d$colony_season <- interaction(d$home_colony,d$year,drop=TRUE)
d$plot_week <- interaction(d$plot,d$week,drop=TRUE)
d$context <- interaction(d$year,d$plot,d$period,drop=TRUE)
# Explicit weekly lattice, including unobserved levels. Within-season AR process
# is shared by same-week day/night profiles, with distinct processes across years.
date <- as.Date(d$week); origins <- tapply(date,d$year,min)
week_index <- as.integer((date-as.Date(origins[as.character(d$year)],origin='1970-01-01'))/7)+1L
stopifnot(all(week_index>=1),all(abs((date-as.Date(origins[as.character(d$year)],origin='1970-01-01'))/7-round((date-as.Date(origins[as.character(d$year)],origin='1970-01-01'))/7))<1e-8))
d$week_index <- factor(week_index,levels=seq_len(max(week_index)))
d$week_coordinate <- numFactor(week_index)
d$log_bins <- as.numeric(scale(log1p(d$n_bins)));d$days <- as.numeric(scale(d$n_days));d$effort <- as.numeric(scale(d$known_active_fraction))
raw <- cbind(spatial=log1p(d$nest_entropy),partners=log1p(d$n_partners),social=qlogis(pmin(.98,pmax(.02,d$social_fraction))))
z <- scale(raw); summaries <- list(); components <- list();fits <- list();checks <- list()
control <- glmmTMBControl(optCtrl=list(iter.max=1500,eval.max=2500,rel.tol=1e-10,x.tol=1e-10))
for(trait in colnames(z)){
 d$response <- z[,trait];cat('trait',trait,nrow(d),'profiles\n')
 for(kind in c('independent_week','ou_week')){
  # diag/ar1 share identical weekly design and other random effects: comparison
  # changes serial structure rather than silently dropping shared-week effects.
  # Explicit numeric coordinates preserve gaps even if a week is absent globally.
  # OU covariance on a weekly lattice equals a positive-rho AR1 covariance.
  temporal <- if(kind=='ou_week')'ou(week_coordinate+0|individual_season)' else 'homdiag(week_coordinate+0|individual_season)'
  formula <- as.formula(paste('response~context+log_bins+days+effort+(1|individual)+(1|individual_season)+(1|colony_season)+(1|plot_week)+',temporal))
  cat('fit',kind,'\n');f <- glmmTMB(formula,data=d,family=gaussian(),REML=FALSE,control=control)
  initial_gradient <- tryCatch(max(abs(f$obj$gr(f$fit$par))),error=function(e)Inf)
  polished <- FALSE
  if(initial_gradient>=.01 || !isTRUE(f$sdr$pdHess)){
   cat('polish with BFGS; initial gradient',initial_gradient,'\n')
   initial <- list(beta=unname(fixef(f)$cond),betadisp=unname(fixef(f)$disp),theta=unname(getME(f,'theta')))
   f <- update(f,start=initial,control=glmmTMBControl(optimizer=optim,optArgs=list(method='BFGS'),
      optCtrl=list(maxit=1500,reltol=1e-14)))
   polished <- TRUE
  }
  saveRDS(f,file.path(out,paste0(trait,'_',kind,'.rds')));fits[[paste(trait,kind)]] <- f
  vc <- VarCorr(f)$cond;variances <- sapply(vc,function(v)mean(diag(v)))
  # duplicate individual_season name for temporal term gets suffix .1 in VarCorr.
  total <- sum(variances)+sigma(f)^2
  serial <- vc[[length(vc)]];rho <- if(nrow(serial)>1)attr(serial,'correlation')[1,2] else NA_real_
  re <- residuals(f,type='response');dd <- data.frame(individual=d$individual,year=d$year,week=date,residual=re)
  dd <- aggregate(residual~individual+year+week,dd,mean);pairs <- list()
  for(idx in split(seq_len(nrow(dd)),interaction(dd$individual,dd$year,drop=TRUE))){h <- dd[idx,];h <- h[order(h$week),];if(nrow(h)>1){valid <- which(diff(h$week)==7);if(length(valid))pairs[[length(pairs)+1]] <- cbind(h$residual[valid],h$residual[valid+1])}}
  paired <- if(length(pairs))do.call(rbind,pairs) else matrix(numeric(),ncol=2)
  lag <- if(nrow(paired)>2)cor(paired[,1],paired[,2]) else NA_real_
  grad <- tryCatch(max(abs(f$obj$gr(f$fit$par))),error=function(e)Inf)
  good <- f$fit$convergence==0 && isTRUE(f$sdr$pdHess) && is.finite(grad) && grad<.01
  # Predictive covariance concerns the observable, not shrunk BLUP residuals.
  # Aggregate same-week day/night rows identically for observed and simulations.
  fixed <- as.numeric(predict(f,re.form=NA)); grouping <- interaction(d$individual,d$year,date,drop=TRUE)
  template <- aggregate(seq_len(nrow(d)),list(individual=d$individual,year=d$year,week=date),min)
  pair_indices <- list()
  for(idx in split(seq_len(nrow(template)),interaction(template$individual,template$year,drop=TRUE))){hh <- template[idx,];ord <- order(hh$week);idx <- idx[ord];hh <- hh[ord,];if(length(idx)>1){v <- which(diff(hh$week)==7);if(length(v))pair_indices[[length(pair_indices)+1]] <- cbind(idx[v],idx[v+1])}}
  ppairs <- if(length(pair_indices))do.call(rbind,pair_indices) else matrix(numeric(),ncol=2)
  statistic <- function(y){means <- aggregate(y-fixed,list(individual=d$individual,year=d$year,week=date),mean)$x;if(nrow(ppairs)>2)cor(means[ppairs[,1]],means[ppairs[,2]]) else NA_real_}
  actual <- statistic(d$response);set.seed(1742);draws <- simulate(f,nsim=100);replicated <- sapply(draws,statistic)
  checks[[length(checks)+1]] <- data.frame(trait=trait,model=kind,observed_adjusted_lag1=actual,
    predictive_lower=quantile(replicated,.025),predictive_upper=quantile(replicated,.975),
    supported=actual>=quantile(replicated,.025)&&actual<=quantile(replicated,.975))
  write.csv(do.call(rbind,checks),file.path(out,'temporal_predictive_checks.csv'),row.names=FALSE)
  summaries[[length(summaries)+1]] <- data.frame(trait=trait,model=kind,converged=good,pd_hessian=f$sdr$pdHess,
   optimizer_code=f$fit$convergence,max_gradient=grad,initial_max_gradient=initial_gradient,bfgs_polished=polished,loglik=as.numeric(logLik(f)),aic=AIC(f),
   individual_variance=variances['individual'],conditional_persistent_fraction=variances['individual']/total,
   weekly_process_rho=rho,conditional_residual_adjacent_week_rho=lag,adjacent_pairs=nrow(paired))
  for(group in names(variances))components[[length(components)+1]] <- data.frame(trait=trait,model=kind,group=group,variance=variances[group])
  write.csv(do.call(rbind,summaries),file.path(out,'temporal_comparison.csv'),row.names=FALSE)
 }
}
write.csv(do.call(rbind,components),file.path(out,'variance_components.csv'),row.names=FALSE)
qc <- do.call(rbind,summaries)
writeLines(capture.output(sessionInfo()),file.path(out,'R_session.txt'))
gate <- list(status=if(all(qc$converged))'numerical_checks_passed' else 'scientific_stop',
 profiles=nrow(d),individuals=nlevels(d$individual),calendar_week_levels=nlevels(d$week_index),
 model='Univariate Gaussian ML sensitivity fits with independent versus coordinate-based OU shared individual-season weekly process (positive AR1 on weekly lattice); other crossed effects retained',
 limitations=c('Not a replacement multivariate Bayesian posterior','Conditional residual decorrelation alone does not establish predictive adequacy','No heritability or fixed personality claim','AR process restarts across seasons; persistent individual intercept links years'))
gate$predictive_checks <- do.call(rbind,checks)
write_json(gate,file.path(out,'temporal_gate.json'),pretty=TRUE,auto_unbox=TRUE)
