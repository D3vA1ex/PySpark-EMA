from pyspark.sql import DataFrame, Column, functions as f
from pyspark.sql.types import DoubleType, IntegerType
from typing import List

class EMA:

    def __init__(self, period: int, target: str, result: str, groupby: List[str], sortby: List[str]):
        self.__period: int = period
        self.__a: float = 2 / (self.__period + 1)
        self.__target: str = target
        self.__result: str = result
        self.__groupby: List[str] = groupby
        self.__sortby: List[str] = sortby

    def fit_predict(self, input_df: DataFrame) -> DataFrame:
        input_df = (
            input_df
            .withColumn('i', f.lit(0).cast(IntegerType()))
            .withColumn(self.__result, f.lit(None).cast(DoubleType()))
        )

        input_cols = [*self.__sortby, *self.__groupby, self.__target]
        period = self.__period - 1
        alpha = self.__a

        def model(accum: Column, cur_item: Column):
            prev_item = f.element_at(accum, -1)
            cur_i = prev_item['i'] + 1
            cur_result = (
                f.when(cur_i < period, prev_item[self.__result] + cur_item[self.__target])
                .when(cur_i == period, (prev_item[self.__result] + cur_item[self.__target]) / (self.__period))
                .otherwise(prev_item[self.__result] + alpha * (cur_item[self.__target] - prev_item[self.__result]))
            )
            main_cols = [cur_item[col].alias(col) for col in input_cols]
            new_record = f.array(f.struct(*main_cols, cur_i.alias('i'), cur_result.alias(self.__result)))
            return f.array_union(accum, new_record)

        initial_struct_cols = [f.col('partition_array').getItem(0)[col].alias(col) for col in [*input_cols, 'i']]
        return (
            input_df
            .select(*input_cols, 'i', self.__result)
            .groupBy(*self.__groupby)
            .agg(
                f.sort_array(
                    f.collect_list(f.struct(*input_cols, 'i', self.__result))
                ).alias('partition_array')
            )
            .withColumn('new_partitioned_array', f.aggregate(
                f.slice('partition_array', 2, f.size('partition_array')),
                f.array(f.struct(*initial_struct_cols, f.col('partition_array').getItem(0)[self.__target].alias(self.__result))),
                model)
            ).select(f.inline('new_partitioned_array'))
        ).withColumn(self.__result, f.when(f.col('i') < period, None).otherwise(f.col(self.__result))).drop('i')
