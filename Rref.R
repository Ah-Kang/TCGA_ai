# 🌟 [해결사] 특정 국가 서버 대신, 전 세계에서 가장 안정적인 R 공식 클라우드 서버(0-Cloud)를 지정합니다.
options(repos = c(CRAN = "https://cloud.r-project.org/"))

# 인터넷 연결 방식을 맥북 표준(libcurl)으로 강제 고정하여 접속 오류를 방지합니다.
options(download.file.method = "libcurl")

# 아래는 교수님이 주신 기존 코드와 동일합니다.
if (!require("BiocManager", quietly = TRUE)) install.packages("BiocManager")
BiocManager::install("recount3", ask = FALSE)
BiocManager::install("recount", ask = FALSE)

library(recount3)
library(recount)

human_projects <- available_projects()
proj_luad <- subset(human_projects, project == "LUAD" & file_source == "tcga")
rse_luad <- create_rse(proj_luad)
assay(rse_luad, "counts") <- transform_counts(rse_luad)

proj_lung <- subset(human_projects, project == "LUNG" & file_source == "gtex")
rse_lung <- create_rse(proj_lung)

# QC 탈락 샘플(EXCLUDE) 제거
rse_lung <- rse_lung[, colData(rse_lung)$gtex.smafrze == "RNASEQ"]

assay(rse_lung, "counts") <- transform_counts(rse_lung)

write.csv(assay(rse_luad, "counts"), "tcga_luad_counts.csv")
write.csv(as.data.frame(colData(rse_luad)), "tcga_luad_metadata.csv")
write.csv(assay(rse_lung, "counts"), "gtex_lung_counts.csv")
write.csv(as.data.frame(colData(rse_lung)), "gtex_lung_metadata.csv")
