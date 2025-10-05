from pyspark.sql import SparkSession, functions as f
from pyspark.sql.types import StructType, StructField, IntegerType, TimestampType, FloatType

from model.ema import EMA
from functools import reduce

spark: SparkSession = (
    SparkSession
    .builder
    .master("local[*]")
    .appName('test_app')
    .getOrCreate()
)

stocks_schema = StructType([
    StructField('Date', TimestampType()),
    StructField('Open', FloatType()),
    StructField('High', FloatType()),
    StructField('Low', FloatType()),
    StructField('Close', FloatType()),
    StructField('Volume', IntegerType()),
    StructField('OpenInt', FloatType()),
])
stocks_df = (
    spark.read
    .csv('./data/stocks', sep=',', inferSchema=True, header=True, dateFormat='yyyy-MM-dd')
    .where(f.col('close').isNotNull() & (f.col('close') > 0))
    .where(f.col('date') >= f.to_timestamp(f.lit('2017-01-01')))
    .withColumn('stock_comp_name', f.element_at(f.split(f.input_file_name(), '/'), -1))
    .dropna()
)

company_names = ['a.us.txt', 'adbe.us.txt', 'amd.us.txt', 'goog.us.txt', 'intc.us.txt', 'msft.us.txt', 'nvda.us.txt']

comp_df_list = [stocks_df.where(f.col('stock_comp_name') == comp_name) for comp_name in company_names]

stocks_df = reduce(lambda x, y: x.unionByName(y), comp_df_list)

ema = EMA(period=5, target='close', result='predict', groupby=['stock_comp_name'], sortby=['Date'])
predicted_df = ema.fit_predict(stocks_df)
(predicted_df
    .where(f.col('stock_comp_name') == 'adbe.us.txt')
    .orderBy('Date')
).show(20, truncate=False)
