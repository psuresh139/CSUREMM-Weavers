# Reweight existing joint posterior samples for covariance-prior scale changes.
# With unchanged nu, inverse-Wishart determinant terms cancel. MCMCglmm scale
# Psi=nu*V, so log density ratio up to a draw-independent constant is
# -.5*nu*(new_scale-old_scale)*trace(Sigma^{-1}). No new likelihood fit.
args <- commandArgs(trailingOnly=TRUE);out <- args[1];fits <- readRDS(file.path(out,'hierarchical_chains.rds'));v <- do.call(rbind,lapply(fits,function(f)as.matrix(f$VCV)));traits <- c('spatial','partners','social');nu <- 3.002
trinv <- function(group){idx <- matrix(NA_integer_,3,3);for(i in 1:3)for(j in 1:3)idx[i,j] <- match(paste0('trait',traits[i],':trait',traits[j],'.',group),colnames(v));apply(v[,as.vector(idx),drop=FALSE],1,function(row)sum(diag(solve(matrix(row,3,3)))))}
uid <- trinv('individual');all <- uid+trinv('individual_week')+trinv('units')
for(group in c('individual_season','colony_season','plot_week'))all <- all+rowSums(1/v[,paste0('trait',traits,'.',group),drop=FALSE])
repeatability <- matrix(0,nrow(v),3)
for(j in 1:3){t <- traits[j];n <- v[,paste0('trait',t,':trait',t,'.individual')];den <- n+v[,paste0('trait',t,'.individual_season')]+v[,paste0('trait',t,'.colony_season')]+v[,paste0('trait',t,':trait',t,'.individual_week')]+v[,paste0('trait',t,'.plot_week')]+v[,paste0('trait',t,':trait',t,'.units')];repeatability[,j] <- n/den}
base_ess <- min(read.csv(file.path(out,'hierarchical_convergence.csv'))$ess)
results <- list();index <- 1
for(scope in c('persistent_individual_covariance','all_covariance_blocks'))for(scale in c(.25,.9,.95,1,1.05,1.1,4)){
 logw <- -.5*nu*(scale-1)*(if(scope=='persistent_individual_covariance')uid else all);w <- exp(logw-max(logw));w <- w/sum(w);ess <- 1/sum(w^2);adjusted_ess <- ess*min(1,base_ess/nrow(v));supported <- adjusted_ess>=200 && max(w)<=.01
 for(j in 1:3){results[[index]] <- data.frame(scope=scope,prior_scale=scale,trait=traits[j],importance_ess=ess,conservative_adjusted_ess=adjusted_ess,max_weight=max(w),overlap_supported=supported,reweighted_mean=if(supported)sum(w*repeatability[,j]) else NA_real_,base_mean=mean(repeatability[,j]),mean_shift=if(supported)sum(w*repeatability[,j])-mean(repeatability[,j]) else NA_real_);index <- index+1}}
write.csv(do.call(rbind,results),file.path(out,'covariance_prior_sensitivity.csv'),row.names=FALSE)
