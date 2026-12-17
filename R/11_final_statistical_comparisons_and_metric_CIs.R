# ============================================================
# 11_final_statistical_comparisons_and_metric_CIs.R
# Framingham CVD ML Study - Peer Review Revision
# ============================================================
# Purpose:
#   Final statistical analyses requested by Reviewer 3 using
#   ONLY frozen independent-test predictions.
#
#   1. Paired DeLong: Logistic vs Stacked ROC-AUC
#   2. Paired DeLong: Logistic vs each other model (Holm-adjusted)
#   3. ROC-AUC with 95% DeLong CI for all models
#   4. 95% Wilson CIs for accuracy, sensitivity, specificity,
#      PPV and NPV at the fixed 0.50 threshold
#   5. Stratified bootstrap 95% CIs for F1 and MCC
#
# No model fitting. No threshold optimization. No figures.
# No Shiny files are modified.
# ============================================================

# 0. SETUP ---------------------------------------------------
required_packages <- c("here","dplyr","readr","tibble","purrr","pROC")
missing_packages <- required_packages[!vapply(required_packages, requireNamespace, quietly=TRUE, FUN.VALUE=logical(1))]
if (length(missing_packages) > 0) install.packages(missing_packages, repos="https://cloud.r-project.org")
invisible(lapply(required_packages, library, character.only=TRUE))
options(dplyr.summarise.inform=FALSE, scipen=999)
set.seed(42)
dir.create(here::here("tables"), showWarnings=FALSE)
dir.create(here::here("artifacts"), showWarnings=FALSE)
dir.create(here::here("logs"), showWarnings=FALSE)
cat("\n============================================\nSCRIPT 11: FINAL STATISTICAL COMPARISONS\n============================================\n\n")

# 1. LOAD FROZEN TEST PREDICTIONS ----------------------------
test_prob_path <- here::here("artifacts","final_test_probabilities.rds")
if (!file.exists(test_prob_path)) stop("Missing artifacts/final_test_probabilities.rds. Run finalized Script 06 first.", call.=FALSE)
test_probs <- readRDS(test_prob_path)
model_names <- c("Logistic","RandomForest","DecisionTree","XGBoost","SVM","NeuralNet","kNN","AdaBoost","NaiveBayes","Stacked")
required_columns <- c("RANDID","CVD",model_names)
missing_columns <- setdiff(required_columns,names(test_probs))
if (length(missing_columns)>0) stop("Missing columns: ",paste(missing_columns,collapse=", "),call.=FALSE)
test_probs$CVD <- factor(test_probs$CVD,levels=c("No","Yes"))
if (anyNA(test_probs$CVD)) stop("Unexpected CVD coding.",call.=FALSE)
if (anyDuplicated(test_probs$RANDID)) stop("Duplicate RANDID in test predictions.",call.=FALSE)
if (any(!complete.cases(test_probs[model_names]))) stop("Missing test probabilities.",call.=FALSE)
for (m in model_names) if (any(test_probs[[m]]<0 | test_probs[[m]]>1)) stop("Invalid probabilities for ",m,call.=FALSE)

test_audit <- tibble::tibble(
  Metric=c("Independent test participants","Unique RANDID values","CVD No","CVD Yes","CVD prevalence (%)","Models evaluated"),
  Value=c(nrow(test_probs),dplyr::n_distinct(test_probs$RANDID),sum(test_probs$CVD=="No"),sum(test_probs$CVD=="Yes"),round(100*mean(test_probs$CVD=="Yes"),2),length(model_names))
)
print(test_audit,width=Inf)
readr::write_csv(test_audit,here::here("tables","script11_independent_test_audit.csv"))

# 2. ROC OBJECTS + AUC CIs -----------------------------------
make_roc <- function(prob) pROC::roc(response=test_probs$CVD,predictor=prob,levels=c("No","Yes"),direction="<",quiet=TRUE)
roc_objects <- setNames(lapply(model_names,function(m) make_roc(test_probs[[m]])),model_names)
auc_ci_table <- purrr::map_dfr(model_names,function(m){
  r <- roc_objects[[m]]; ci <- as.numeric(pROC::ci.auc(r,method="delong"))
  tibble::tibble(Model=m,ROC_AUC=as.numeric(pROC::auc(r)),AUC_95CI_Lower=ci[1],AUC_95CI_Upper=ci[3])
}) %>% dplyr::arrange(dplyr::desc(ROC_AUC))
cat("\n============================================\nROC-AUC WITH 95% CI\n============================================\n")
print(auc_ci_table,width=Inf,n=Inf)
readr::write_csv(auc_ci_table,here::here("tables","script11_auc_95ci_all_models.csv"))

# 3. PRIMARY PAIRED DELONG: LOGISTIC VS STACKED --------------
dls <- pROC::roc.test(roc_objects[["Logistic"]],roc_objects[["Stacked"]],method="delong",paired=TRUE,alternative="two.sided")
auc_logistic <- as.numeric(pROC::auc(roc_objects[["Logistic"]]))
auc_stacked <- as.numeric(pROC::auc(roc_objects[["Stacked"]]))
delong_logistic_vs_stacked <- tibble::tibble(
  Model_1="Logistic",Model_2="Stacked",AUC_Model_1=auc_logistic,AUC_Model_2=auc_stacked,
  AUC_Difference_Model1_minus_Model2=auc_logistic-auc_stacked,
  DeLong_Z=as.numeric(dls$statistic),P_Value=as.numeric(dls$p.value),Significant_0_05=as.numeric(dls$p.value)<0.05
)
cat("\n============================================\nPAIRED DELONG: LOGISTIC VS STACKED\n============================================\n")
print(delong_logistic_vs_stacked,width=Inf)
readr::write_csv(delong_logistic_vs_stacked,here::here("tables","script11_delong_logistic_vs_stacked.csv"))

# 4. LOGISTIC VS ALL OTHER MODELS ----------------------------
comparison_models <- setdiff(model_names,"Logistic")
delong_logistic_all <- purrr::map_dfr(comparison_models,function(m){
  z <- pROC::roc.test(roc_objects[["Logistic"]],roc_objects[[m]],method="delong",paired=TRUE,alternative="two.sided")
  a <- as.numeric(pROC::auc(roc_objects[[m]]))
  tibble::tibble(Reference_Model="Logistic",Comparison_Model=m,Logistic_AUC=auc_logistic,Comparison_AUC=a,
                 AUC_Difference_Logistic_minus_Comparison=auc_logistic-a,DeLong_Z=as.numeric(z$statistic),P_Value=as.numeric(z$p.value))
}) %>% dplyr::mutate(P_Value_Holm=p.adjust(P_Value,method="holm"),Significant_Unadjusted_0_05=P_Value<0.05,Significant_Holm_0_05=P_Value_Holm<0.05) %>% dplyr::arrange(P_Value_Holm)
cat("\n============================================\nPAIRED DELONG: LOGISTIC VS ALL OTHER MODELS\n============================================\n")
print(delong_logistic_all,width=Inf,n=Inf)
readr::write_csv(delong_logistic_all,here::here("tables","script11_delong_logistic_vs_all_models.csv"))

# 5. OPTIONAL ALL-PAIR INTERNAL AUDIT ------------------------
all_pairs <- utils::combn(model_names,2,simplify=FALSE)
delong_all_pairs <- purrr::map_dfr(all_pairs,function(pair){
  m1<-pair[1]; m2<-pair[2]
  z<-pROC::roc.test(roc_objects[[m1]],roc_objects[[m2]],method="delong",paired=TRUE,alternative="two.sided")
  a1<-as.numeric(pROC::auc(roc_objects[[m1]])); a2<-as.numeric(pROC::auc(roc_objects[[m2]]))
  tibble::tibble(Model_1=m1,Model_2=m2,AUC_Model_1=a1,AUC_Model_2=a2,AUC_Difference_Model1_minus_Model2=a1-a2,P_Value=as.numeric(z$p.value))
}) %>% dplyr::mutate(P_Value_Holm=p.adjust(P_Value,method="holm"))
readr::write_csv(delong_all_pairs,here::here("tables","script11_delong_all_pairwise_internal.csv"))

# 6. CONFUSION COUNTS ----------------------------------------
confusion_counts <- function(truth,prob,threshold=0.50){
  truth<-factor(truth,levels=c("No","Yes")); pred<-factor(ifelse(prob>=threshold,"Yes","No"),levels=c("No","Yes"))
  list(TP=as.numeric(sum(pred=="Yes" & truth=="Yes")),TN=as.numeric(sum(pred=="No" & truth=="No")),
       FP=as.numeric(sum(pred=="Yes" & truth=="No")),FN=as.numeric(sum(pred=="No" & truth=="Yes")))
}

# 7. WILSON CI -----------------------------------------------
wilson_ci <- function(successes,total,conf.level=0.95){
  successes<-as.numeric(successes); total<-as.numeric(total)
  if(total<=0) return(c(estimate=NA_real_,lower=NA_real_,upper=NA_real_))
  z<-qnorm(1-(1-conf.level)/2); p<-successes/total; den<-1+z^2/total
  centre<-(p+z^2/(2*total))/den
  half<-(z/den)*sqrt(p*(1-p)/total+z^2/(4*total^2))
  c(estimate=p,lower=max(0,centre-half),upper=min(1,centre+half))
}

# 8. FIXED-THRESHOLD METRICS + WILSON CIs -------------------
fixed_threshold <- 0.50
fixed_threshold_metric_ci <- purrr::map_dfr(model_names,function(m){
  cts<-confusion_counts(test_probs$CVD,test_probs[[m]],fixed_threshold)
  tp<-cts$TP; tn<-cts$TN; fp<-cts$FP; fn<-cts$FN
  sens<-wilson_ci(tp,tp+fn); spec<-wilson_ci(tn,tn+fp); ppv<-wilson_ci(tp,tp+fp); npv<-wilson_ci(tn,tn+fn); acc<-wilson_ci(tp+tn,tp+tn+fp+fn)
  f1den<-2*tp+fp+fn; f1<-if(f1den==0) NA_real_ else 2*tp/f1den
  ba<-mean(c(sens["estimate"],spec["estimate"]),na.rm=TRUE)
  mccden<-sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)); mcc<-if(!is.finite(mccden)||mccden==0) NA_real_ else (tp*tn-fp*fn)/mccden
  tibble::tibble(Model=m,Threshold=fixed_threshold,TP=tp,TN=tn,FP=fp,FN=fn,
    Accuracy=unname(acc["estimate"]),Accuracy_95CI_Lower=unname(acc["lower"]),Accuracy_95CI_Upper=unname(acc["upper"]),
    Sensitivity=unname(sens["estimate"]),Sensitivity_95CI_Lower=unname(sens["lower"]),Sensitivity_95CI_Upper=unname(sens["upper"]),
    Specificity=unname(spec["estimate"]),Specificity_95CI_Lower=unname(spec["lower"]),Specificity_95CI_Upper=unname(spec["upper"]),
    PPV=unname(ppv["estimate"]),PPV_95CI_Lower=unname(ppv["lower"]),PPV_95CI_Upper=unname(ppv["upper"]),
    NPV=unname(npv["estimate"]),NPV_95CI_Lower=unname(npv["lower"]),NPV_95CI_Upper=unname(npv["upper"]),
    F1=f1,MCC=mcc,Balanced_Accuracy=ba)
})
cat("\n============================================\nFIXED-THRESHOLD METRICS WITH 95% CI\n============================================\n")
print(fixed_threshold_metric_ci,width=Inf,n=Inf)
readr::write_csv(fixed_threshold_metric_ci,here::here("tables","script11_fixed_threshold_metric_95ci.csv"))

# 9. STRATIFIED BOOTSTRAP CIs FOR F1 AND MCC ----------------
metric_from_indices <- function(indices,prob,threshold=0.50){
  cts<-confusion_counts(test_probs$CVD[indices],prob[indices],threshold)
  tp<-cts$TP; tn<-cts$TN; fp<-cts$FP; fn<-cts$FN
  f1den<-2*tp+fp+fn; f1<-if(f1den==0) NA_real_ else 2*tp/f1den
  mccden<-sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)); mcc<-if(!is.finite(mccden)||mccden==0) NA_real_ else (tp*tn-fp*fn)/mccden
  c(F1=f1,MCC=mcc)
}
negative_indices<-which(test_probs$CVD=="No"); positive_indices<-which(test_probs$CVD=="Yes")
bootstrap_reps<-2000L
set.seed(11042)
bootstrap_f1_mcc <- purrr::map_dfr(model_names,function(m){
  prob<-test_probs[[m]]
  boot<-replicate(bootstrap_reps,{
    idx<-c(sample(negative_indices,length(negative_indices),replace=TRUE),sample(positive_indices,length(positive_indices),replace=TRUE))
    metric_from_indices(idx,prob,fixed_threshold)
  })
  boot<-t(boot); obs<-metric_from_indices(seq_len(nrow(test_probs)),prob,fixed_threshold)
  tibble::tibble(Model=m,Bootstrap_Repetitions=bootstrap_reps,F1=unname(obs["F1"]),
    F1_95CI_Lower=as.numeric(quantile(boot[,"F1"],0.025,na.rm=TRUE,names=FALSE)),F1_95CI_Upper=as.numeric(quantile(boot[,"F1"],0.975,na.rm=TRUE,names=FALSE)),
    MCC=unname(obs["MCC"]),MCC_95CI_Lower=as.numeric(quantile(boot[,"MCC"],0.025,na.rm=TRUE,names=FALSE)),MCC_95CI_Upper=as.numeric(quantile(boot[,"MCC"],0.975,na.rm=TRUE,names=FALSE)))
})
cat("\n============================================\nBOOTSTRAP 95% CI FOR F1 AND MCC\n============================================\n")
print(bootstrap_f1_mcc,width=Inf,n=Inf)
readr::write_csv(bootstrap_f1_mcc,here::here("tables","script11_bootstrap_f1_mcc_95ci.csv"))

# 10. COMBINE CLASSIFICATION RESULTS -------------------------
classification_metrics_with_ci <- fixed_threshold_metric_ci %>%
  dplyr::left_join(bootstrap_f1_mcc %>% dplyr::select(Model,F1_95CI_Lower,F1_95CI_Upper,MCC_95CI_Lower,MCC_95CI_Upper),by="Model")
readr::write_csv(classification_metrics_with_ci,here::here("tables","script11_classification_metrics_with_95ci.csv"))

# 11. PRINCIPAL MODELS: LOGISTIC + STACKED ------------------
principal_model_reporting <- auc_ci_table %>%
  dplyr::filter(Model %in% c("Logistic","Stacked")) %>%
  dplyr::left_join(classification_metrics_with_ci,by="Model") %>%
  dplyr::arrange(match(Model,c("Logistic","Stacked")))
cat("\n============================================\nPRINCIPAL MODEL REPORTING SUMMARY\n============================================\n")
print(principal_model_reporting,width=Inf,n=Inf)
readr::write_csv(principal_model_reporting,here::here("tables","script11_principal_model_reporting.csv"))

# 12. MANUSCRIPT-READY CI STRINGS ----------------------------
format3 <- function(x) ifelse(is.na(x),NA_character_,sprintf("%.3f",x))
manuscript_metric_strings <- classification_metrics_with_ci %>% dplyr::transmute(
  Model=Model,
  Sensitivity_95CI=paste0(format3(Sensitivity)," (",format3(Sensitivity_95CI_Lower),"-",format3(Sensitivity_95CI_Upper),")"),
  Specificity_95CI=paste0(format3(Specificity)," (",format3(Specificity_95CI_Lower),"-",format3(Specificity_95CI_Upper),")"),
  PPV_95CI=paste0(format3(PPV)," (",format3(PPV_95CI_Lower),"-",format3(PPV_95CI_Upper),")"),
  NPV_95CI=paste0(format3(NPV)," (",format3(NPV_95CI_Lower),"-",format3(NPV_95CI_Upper),")"),
  F1_95CI=paste0(format3(F1)," (",format3(F1_95CI_Lower),"-",format3(F1_95CI_Upper),")"),
  MCC_95CI=paste0(format3(MCC)," (",format3(MCC_95CI_Lower),"-",format3(MCC_95CI_Upper),")")
)
readr::write_csv(manuscript_metric_strings,here::here("tables","script11_manuscript_metric_ci_strings.csv"))

# 13. SUMMARY ------------------------------------------------
statistical_comparison_summary <- tibble::tibble(
  Metric=c("Independent test N","Independent test CVD events","Logistic ROC-AUC","Stacked ROC-AUC","Logistic minus Stacked AUC","Paired DeLong P value: Logistic vs Stacked","Logistic vs Stacked statistically significant at 0.05","Logistic-vs-other comparisons significant after Holm correction","Fixed classification threshold","Bootstrap repetitions for F1/MCC CI"),
  Value=c(as.character(nrow(test_probs)),as.character(sum(test_probs$CVD=="Yes")),sprintf("%.6f",auc_logistic),sprintf("%.6f",auc_stacked),sprintf("%.6f",auc_logistic-auc_stacked),sprintf("%.6g",as.numeric(dls$p.value)),ifelse(as.numeric(dls$p.value)<0.05,"Yes","No"),as.character(sum(delong_logistic_all$Significant_Holm_0_05,na.rm=TRUE)),sprintf("%.2f",fixed_threshold),as.character(bootstrap_reps))
)
cat("\n============================================\nSCRIPT 11 STATISTICAL SUMMARY\n============================================\n")
print(statistical_comparison_summary,width=Inf)
readr::write_csv(statistical_comparison_summary,here::here("tables","script11_statistical_comparison_summary.csv"))

# 14. SAVE RESULTS + REPORT ----------------------------------
saveRDS(list(test_audit=test_audit,auc_ci=auc_ci_table,delong_logistic_vs_stacked=delong_logistic_vs_stacked,delong_logistic_vs_all=delong_logistic_all,classification_metrics_with_ci=classification_metrics_with_ci,principal_model_reporting=principal_model_reporting,statistical_summary=statistical_comparison_summary),here::here("artifacts","script11_final_statistical_results.rds"))

sink(here::here("logs","script11_final_statistical_comparisons_report.txt"))
cat("SCRIPT 11: FINAL STATISTICAL COMPARISONS\n========================================\n\n")
cat("Independent test audit:\n"); print(test_audit)
cat("\nROC-AUC and 95% CI:\n"); print(auc_ci_table)
cat("\nLogistic vs Stacked paired DeLong:\n"); print(delong_logistic_vs_stacked)
cat("\nLogistic vs all other models:\n"); print(delong_logistic_all)
cat("\nClassification metrics with 95% CI at threshold 0.50:\n"); print(classification_metrics_with_ci)
cat("\nPrincipal-model summary:\n"); print(principal_model_reporting)
cat("\nStatistical summary:\n"); print(statistical_comparison_summary)
sink()
writeLines(capture.output(sessionInfo()),here::here("logs","sessionInfo_script11.txt"))

cat("\n============================================\nSCRIPT 11 COMPLETE\n============================================\n\n")
cat("No models retrained.\nNo thresholds optimized.\nNo figures generated.\nNo Shiny files modified.\n\n")
cat("Key outputs:\n  tables/script11_delong_logistic_vs_stacked.csv\n  tables/script11_delong_logistic_vs_all_models.csv\n  tables/script11_classification_metrics_with_95ci.csv\n  tables/script11_principal_model_reporting.csv\n  tables/script11_statistical_comparison_summary.csv\n")

