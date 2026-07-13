

import pandas as pd
import numpy as np

from pathlib import Path
from scipy.stats import f_oneway
from statsmodels.stats.multicomp import pairwise_tukeyhsd


class StatisticalAnalysis:


    def __init__(self):

        self.project = Path(
            "/content/drive/MyDrive/SEM-EDGE-X"
        )

        self.tables = self.project / "tables"

        self.output = self.project / "statistics"

        self.output.mkdir(
            exist_ok=True
        )


    def load_data(self):

        file = (
            self.tables /
            "master_comparison_combined.csv"
        )

        df = pd.read_csv(file)

        return df



    def confidence_interval(self,df):

        results=[]


        for (dataset,framework),group in df.groupby(
            ["dataset","framework"]
        ):

            row={

                "dataset":dataset,

                "framework":framework

            }


            for metric in [
                "latency_ms",
                "energy_mj",
                "throughput_bps",
                "semantic_accuracy",
                "snr_db"
            ]:


                mean = group[metric].mean()

                std = group[metric].std()

                ci = (
                    1.96 *
                    std /
                    np.sqrt(len(group))
                )


                row[metric+"_mean"]=mean

                row[metric+"_95CI"]=ci


            results.append(row)



        out=pd.DataFrame(results)


        out.to_csv(
            self.output /
            "confidence_intervals.csv",
            index=False
        )


        print("Saved confidence_intervals.csv")



    def anova(self,df):

        results=[]


        for metric in [

            "latency_ms",
            "energy_mj",
            "throughput_bps",
            "semantic_accuracy",
            "snr_db"

        ]:


            groups=[]


            for _,g in df.groupby(
                "framework"
            ):

                groups.append(
                    g[metric]
                )


            f,p=f_oneway(*groups)


            results.append({

                "metric":metric,

                "F_value":f,

                "p_value":p

            })


        out=pd.DataFrame(results)


        out.to_csv(
            self.output /
            "anova_results.csv",
            index=False
        )


        print("Saved anova_results.csv")



    def tukey(self,df):

        results=[]


        for metric in [

            "latency_ms",
            "energy_mj",
            "throughput_bps",
            "semantic_accuracy",
            "snr_db"

        ]:


            tukey = pairwise_tukeyhsd(

                endog=df[metric],

                groups=df["framework"],

                alpha=0.05

            )


            table=pd.DataFrame(

                tukey.summary().data[1:],

                columns=tukey.summary().data[0]

            )


            table["metric"]=metric


            results.append(table)



        out=pd.concat(results)


        out.to_csv(

            self.output /
            "tukey_results.csv",

            index=False

        )


        print("Saved tukey_results.csv")



    def summary(self,df):

        summary=(

            df.groupby(
                ["dataset","framework"]
            )

            [
                [
                "latency_ms",
                "energy_mj",
                "semantic_accuracy"
                ]
            ]

            .mean()

            .reset_index()

        )


        summary.to_csv(

            self.output /
            "statistical_summary.csv",

            index=False

        )


        print("Saved statistical_summary.csv")



    def run(self):

        print("="*60)

        print(
            "SEM-EDGE-X Statistical Evaluation"
        )

        print("="*60)


        df=self.load_data()


        print(
            "Loaded:",
            df.shape
        )


        self.confidence_interval(df)

        self.anova(df)

        self.tukey(df)

        self.summary(df)


        print("\nCompleted Successfully")



if __name__=="__main__":

    StatisticalAnalysis().run()

