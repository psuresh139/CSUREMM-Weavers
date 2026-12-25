# Data-only extraction. Supports serialized R tables in either format.
args <- commandArgs(trailingOnly=TRUE)
source <- args[[1]]; out <- args[[2]]; dir.create(out,recursive=TRUE,showWarnings=FALSE)
e <- new.env()
objects <- tryCatch(suppressWarnings(load(source,envir=e)),error=function(err) NULL)
if (is.null(objects)) {e[['rds_object']] <- readRDS(source);objects <- 'rds_object'}
manifest <- list(); serial <- 0L
emit <- function(value,path) {
 if (is.data.frame(value)) {
  for (i in seq_along(value)) {
   if (inherits(value[[i]],'POSIXt')) value[[i]] <- format(value[[i]],'%Y-%m-%dT%H:%M:%S')
   if (inherits(value[[i]],'Date')) value[[i]] <- format(value[[i]],'%Y-%m-%d')
   if (is.list(value[[i]])) stop(paste('Unconverted list column',path,names(value)[i]))
  }
  serial <<- serial+1L; file <- sprintf('object_%04d.csv',serial)
  write.csv(value,file.path(out,file),row.names=FALSE,na='',fileEncoding='UTF-8')
  manifest[[length(manifest)+1L]] <<- data.frame(object_path=path,file=file,kind='data_frame',rows=nrow(value))
 } else if (is.matrix(value)) {
  serial <<- serial+1L;file <- sprintf('object_%04d.csv',serial)
  rows <- rownames(value);cols <- colnames(value)
  if(is.null(rows))rows<-as.character(seq_len(nrow(value)))
  if(is.null(cols))cols<-as.character(seq_len(ncol(value)))
  long <- expand.grid(nest_a=rows,nest_b=cols,stringsAsFactors=FALSE)
  long$value <- as.vector(value)
  long$matrix_context <- path
  write.csv(long,file.path(out,file),row.names=FALSE,na='',fileEncoding='UTF-8')
  manifest[[length(manifest)+1L]] <<- data.frame(object_path=path,file=file,kind='matrix_long',rows=nrow(long))
 } else if (is.list(value)) {
  names_ <- names(value);if(is.null(names_))names_<-as.character(seq_along(value))
  for(i in seq_along(value))emit(value[[i]],paste(path,names_[i],sep='/'))
 } else if (is.atomic(value)) {
  emit(data.frame(value=as.character(value),stringsAsFactors=FALSE),path)
 } else stop(paste('Unsupported R object',path,paste(class(value),collapse=',')))
}
for (name in objects) emit(e[[name]],name)
write.csv(do.call(rbind,manifest),file.path(out,'objects.csv'),row.names=FALSE,fileEncoding='UTF-8')
