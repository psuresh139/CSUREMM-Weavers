args <- commandArgs(trailingOnly=TRUE); out <- args[1];prior_value <- if(length(args)>=3)as.numeric(args[3]) else 1
stopifnot(is.finite(prior_value),prior_value>0)
suppressPackageStartupMessages({library(MCMCglmm);library(coda);library(jsonlite)})
d <- read.csv(file.path(out,'weekly_profiles.csv'));d <- d[tolower(as.character(d$eligible))=='true',];stopifnot(nrow(d)>100,!anyNA(d$individual))
d$individual <- factor(d$individual);d$individual_season <- interaction(d$individual,d$year,drop=TRUE)
d$individual_week <- interaction(d$individual,d$week,drop=TRUE);d$plot_week <- interaction(d$plot,d$week,drop=TRUE)
d$colony_season <- interaction(d$home_colony,d$year,drop=TRUE);d$context <- interaction(d$year,d$plot,d$period,drop=TRUE)
d$log_bins <- as.numeric(scale(log1p(d$n_bins)));d$days <- as.numeric(scale(d$n_days));d$effort <- as.numeric(scale(d$known_active_fraction))
raw <- cbind(spatial=log1p(d$nest_entropy),partners=log1p(d$n_partners),social=qlogis(pmin(.98,pmax(.02,d$social_fraction))))
center <- colMeans(raw);scales <- apply(raw,2,sd);z <- scale(raw,center=center,scale=scales)
d$spatial <- z[,1];d$partners <- z[,2];d$social <- z[,3]
write.csv(data.frame(trait=colnames(raw),center=center,scale=scales),file.path(out,'hierarchical_scaling.csv'),row.names=FALSE)
# Crossed individual and observed-colony/season effects. Season deviations and
# residual covariance keep short-term correlations separate from persistent ones.
fit_one <- function(seed,prior_scale=1,nitt=65000,start_cov=NULL) {
 set.seed(seed)
 prior <- list(R=list(V=diag(3)*prior_scale,nu=3.002),G=list(G1=list(V=diag(3)*prior_scale,nu=3.002),G2=list(V=diag(3)*prior_scale,nu=3.002),G3=list(V=diag(3)*prior_scale,nu=3.002),G4=list(V=diag(3)*prior_scale,nu=3.002),G5=list(V=diag(3)*prior_scale,nu=3.002)))
 MCMCglmm(cbind(spatial,partners,social)~trait-1+trait:context+trait:log_bins+trait:days+trait:effort,
  random=~us(trait):individual+idh(trait):individual_season+idh(trait):colony_season+us(trait):individual_week+idh(trait):plot_week,
  rcov=~us(trait):units,family=rep('gaussian',3),data=d,prior=prior,start=start_cov,nitt=nitt,burnin=if(nitt<65000)5000 else 15000,thin=if(nitt<65000)15 else 50,verbose=FALSE,pr=TRUE)
}
cat('hierarchy:',nrow(d),'weekly profiles',nlevels(d$individual),'individuals\n')
if(length(args)>1 && args[2]=='--summarize'){fits <- readRDS(file.path(out,'hierarchical_chains.rds'))}else if(length(args)>1 && args[2]=='--warm-refit'){
 previous <- readRDS(file.path(out,'hierarchical_chains.rds'));traits <- c('spatial','partners','social')
 make_start <- function(f){v <- colMeans(f$VCV);mat <- function(group){m <- matrix(0,3,3);for(i in 1:3)for(j in 1:3)m[i,j] <- v[paste0('trait',traits[i],':trait',traits[j],'.',group)];m};list(R=mat('units'),G=list(G1=mat('individual'),G2=diag(v[paste0('trait',traits,'.individual_season')]),G3=diag(v[paste0('trait',traits,'.colony_season')]),G4=if(all(paste0('trait',traits,':trait',traits,'.individual_week')%in%names(v)))mat('individual_week') else diag(.15,3),G5=if(all(paste0('trait',traits,'.plot_week')%in%names(v)))diag(v[paste0('trait',traits,'.plot_week')]) else diag(.05,3)))}
 fits <- lapply(1:2,function(i)fit_one(41+i,prior_scale=prior_value,nitt=20000,start_cov=make_start(previous[[i]])));saveRDS(fits,file.path(out,'hierarchical_chains.rds'))
}else{fits <- lapply(c(42,43),fit_one,prior_scale=prior_value);saveRDS(fits,file.path(out,'hierarchical_chains.rds'))}
v <- mcmc.list(lapply(fits,function(f)mcmc(cbind(f$VCV,f$Sol[,seq_len(ncol(f$X)),drop=FALSE]))));rhat <- gelman.diag(v,multivariate=FALSE,autoburnin=FALSE)$psrf[,1];ess <- effectiveSize(v)
qc <- data.frame(parameter=names(ess),ess=as.numeric(ess),rhat=as.numeric(rhat));write.csv(qc,file.path(out,'hierarchical_convergence.csv'),row.names=FALSE)
passed <- all(is.finite(rhat)) && max(rhat)<1.05 && min(ess)>200
# Increase sampling once if the initial convergence gate fails.
if(!passed){cat('initial convergence gate failed; extending both chains\n');fits <- lapply(1:2,function(i)fit_one(41+i,prior_scale=prior_value,nitt=65000,start_cov=if(exists('make_start'))make_start(fits[[i]]) else NULL));saveRDS(fits,file.path(out,'hierarchical_chains.rds'));v <- mcmc.list(lapply(fits,function(f)mcmc(cbind(f$VCV,f$Sol[,seq_len(ncol(f$X)),drop=FALSE]))));rhat <- gelman.diag(v,multivariate=FALSE,autoburnin=FALSE)$psrf[,1];ess <- effectiveSize(v);qc <- data.frame(parameter=names(ess),ess=as.numeric(ess),rhat=as.numeric(rhat));write.csv(qc,file.path(out,'hierarchical_convergence.csv'),row.names=FALSE);passed <- all(is.finite(rhat))&&max(rhat)<1.05&&min(ess)>200}
samples <- do.call(rbind,lapply(fits,function(f)as.matrix(f$VCV)));write.csv(data.frame(parameter=colnames(samples),mean=colMeans(samples),lower=apply(samples,2,quantile,.025),upper=apply(samples,2,quantile,.975)),file.path(out,'variance_components.csv'),row.names=FALSE)
sol <- do.call(rbind,lapply(fits,function(f)as.matrix(f$Sol)))
write.csv(data.frame(parameter=colnames(sol),mean=colMeans(sol),lower=apply(sol,2,quantile,.025),upper=apply(sol,2,quantile,.975)),file.path(out,'individual_coefficients.csv'),row.names=FALSE)
# Conditional predictive checks retain the fitted environmental/individual
# structure. They test residual spread, not causal identification.
f <- fits[[1]]; y <- as.vector(z);predcheck <- list();set.seed(123)
for(t in 1:3){idx <- ((t-1)*nrow(d)+1):(t*nrow(d));actual <- y[idx];sim_sd <- numeric(100);sim_mean <- numeric(100)
 for(j in 1:100){s <- sample(seq_len(nrow(f$Sol)),1);mu <- as.numeric(f$X%*%f$Sol[s,seq_len(ncol(f$X))])+as.numeric(f$Z%*%f$Sol[s,ncol(f$X)+seq_len(ncol(f$Z))]);sigma <- sqrt(f$VCV[s,paste0('trait',colnames(z)[t],':trait',colnames(z)[t],'.units')]);draw <- rnorm(length(idx),mu[idx],sigma);sim_sd[j] <- sd(draw);sim_mean[j] <- mean(draw)}
 predcheck[[t]] <- data.frame(trait=colnames(z)[t],actual_mean=mean(actual),actual_sd=sd(actual),sim_mean_low=quantile(sim_mean,.025),sim_mean_high=quantile(sim_mean,.975),sim_sd_low=quantile(sim_sd,.025),sim_sd_high=quantile(sim_sd,.975))}
write.csv(do.call(rbind,predcheck),file.path(out,'posterior_predictive_checks.csv'),row.names=FALSE)
traits <- c('spatial','partners','social'); repeatability <- list()
for(t in traits){idx <- paste0('trait',t,':trait',t,'.individual');numerator <- samples[,idx];denom <- numerator+samples[,paste0('trait',t,'.individual_season')]+samples[,paste0('trait',t,'.colony_season')]+samples[,paste0('trait',t,':trait',t,'.individual_week')]+samples[,paste0('trait',t,'.plot_week')]+samples[,paste0('trait',t,':trait',t,'.units')];r <- numerator/denom;repeatability[[t]] <- data.frame(trait=t,mean=mean(r),lower=quantile(r,.025),upper=quantile(r,.975))}
write.csv(do.call(rbind,repeatability),file.path(out,'repeatability.csv'),row.names=FALSE)
# Posterior covariance axes are descriptive rotations, not fitted personality types.
cov <- matrix(0,3,3,dimnames=list(traits,traits))
for(a in traits)for(b in traits)cov[a,b] <- mean(samples[,paste0('trait',a,':trait',b,'.individual')])
e <- eigen(cov,symmetric=TRUE);write.csv(data.frame(trait=traits,e$vectors),file.path(out,'between_individual_axes.csv'),row.names=FALSE)
write.csv(data.frame(axis=1:3,variance=e$values,fraction=e$values/sum(e$values)),file.path(out,'axis_variance.csv'),row.names=FALSE)
writeLines(capture.output(sessionInfo()),file.path(out,'R_session.txt'))
gate <- list(prior_scale=prior_value,passed=passed,max_rhat=max(rhat),min_ess=min(ess),weeks=nrow(d),individuals=nlevels(d$individual),model='multivariate Gaussian mixed model with individual/season/individual-week/colony-season/plot-week effects on transformed summaries; inverse-Wishart covariance priors; not a neural latent factor model',limitations=c('effort conditioning incomplete, especially nighttime','observed dominant colony is a context proxy','transformed summaries are approximate Gaussian responses','repeatability conditional on chosen covariates and priors; not heritability'))
write_json(gate,file.path(out,'hierarchical_gate.json'),pretty=TRUE,auto_unbox=TRUE)
if(!passed)stop('Hierarchical convergence gate failed; do not proceed to HMM')
