suppressPackageStartupMessages(library(Matrix))
args <- commandArgs(trailingOnly=TRUE);out <- args[1]
fits <- readRDS(file.path(out,'hierarchical_chains.rds'));sol <- do.call(rbind,lapply(fits,function(f)as.matrix(f$Sol)))
axes <- read.csv(file.path(out,'between_individual_axes.csv'));rotation <- as.matrix(axes[,2:4]);variance <- read.csv(file.path(out,'axis_variance.csv'))$variance
cols <- colnames(sol);ids <- sub('^traitspatial\\.individual\\.','',grep('^traitspatial\\.individual\\.',cols,value=TRUE))
weekly <- read.csv(file.path(out,'weekly_profiles.csv'));weekly <- weekly[tolower(as.character(weekly$eligible))=='true',]
result <- list()
for(id in ids){indices <- match(paste0('trait',c('spatial','partners','social'),'.individual.',id),cols);if(anyNA(indices))stop('Individual coefficient identity mismatch')
 b <- sol[,indices,drop=FALSE];projected <- sweep(b%*%rotation,2,sqrt(variance),'/');r <- data.frame(individual=id,weekly_profiles=sum(weekly$individual==id),weeks=length(unique(weekly$week[weekly$individual==id])),years=length(unique(weekly$year[weekly$individual==id])))
 for(j in 1:3){for(prefix in c('trait','axis')){draw <- if(prefix=='trait') b[,j] else projected[,j];r[[paste0(prefix,j,'_mean')]] <- mean(draw);r[[paste0(prefix,j,'_lower')]] <- quantile(draw,.025);r[[paste0(prefix,j,'_upper')]] <- quantile(draw,.975)}}
 result[[id]] <- r}
write.csv(do.call(rbind,result),file.path(out,'individual_scores.csv'),row.names=FALSE)
# Residual temporal structure is a scientific adequacy diagnostic, separate from
# numerical sampler convergence. Ordering follows the explicit response matrix.
f <- fits[[1]];coeff <- colMeans(sol);nx <- ncol(f$X);nz <- ncol(f$Z);stopifnot(length(coeff)==nx+nz,nrow(f$X)==3*nrow(weekly))
mu <- as.numeric(f$X%*%coeff[seq_len(nx)])+as.numeric(f$Z%*%coeff[nx+seq_len(nz)])
s <- read.csv(file.path(out,'hierarchical_scaling.csv'));raw <- cbind(log1p(weekly$nest_entropy),log1p(weekly$n_partners),qlogis(pmin(.98,pmax(.02,weekly$social_fraction))))
z <- sweep(sweep(raw,2,s$center,'-'),2,s$scale,'/');residual <- matrix(as.vector(z)-mu,nrow=nrow(weekly),ncol=3)
for(j in 1:3)weekly[[paste0('residual',j)]] <- residual[,j]
write.csv(weekly[,c('individual','year','plot','period','week','residual1','residual2','residual3')],file.path(out,'weekly_conditional_residuals.csv'),row.names=FALSE)

# Paired-period posterior predictive check; conditional BLUP residuals can be
# negatively correlated after shared effects are fitted, so compare replicated
# observed covariance rather than demanding zero conditional correlation.
key <- paste(weekly$individual,weekly$year,weekly$plot,weekly$week,sep='|');day <- which(weekly$period=='daytime');night <- which(weekly$period=='nighttime');match_night <- match(key[day],key[night]);day <- day[!is.na(match_night)];night <- night[match_night[!is.na(match_night)]]
fixed_mean <- as.numeric(f$X%*%coeff[seq_len(nx)]);adjusted <- matrix(as.vector(z)-fixed_mean,nrow=nrow(weekly),ncol=3);replicated <- matrix(NA_real_,100,3);set.seed(124)
for(iteration in 1:100){sample <- sample(seq_len(nrow(f$Sol)),1);random_mu <- as.numeric(f$Z%*%f$Sol[sample,nx+seq_len(nz)]);sim <- matrix(random_mu,nrow=nrow(weekly),ncol=3)
 for(j in 1:3){sigma <- sqrt(f$VCV[sample,paste0('trait',c('spatial','partners','social')[j],':trait',c('spatial','partners','social')[j],'.units')]);sim[,j] <- sim[,j]+rnorm(nrow(weekly),0,sigma);replicated[iteration,j] <- cor(sim[day,j],sim[night,j])}}
paired <- data.frame(trait=c('spatial','partners','social'),matched_pairs=length(day),observed_adjusted_correlation=sapply(1:3,function(j)cor(adjusted[day,j],adjusted[night,j])),predictive_lower=apply(replicated,2,quantile,.025),predictive_upper=apply(replicated,2,quantile,.975));paired$supported <- paired$observed_adjusted_correlation>=paired$predictive_lower & paired$observed_adjusted_correlation<=paired$predictive_upper
write.csv(paired,file.path(out,'same_week_predictive_checks.csv'),row.names=FALSE)
