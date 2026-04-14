import os
import time
import argparse

# 如果环境中设置了 HTTP(S) 代理，requests 可能会通过该代理失败，先清除常见的代理环境变量
for _var in ('HTTP_PROXY', 'http_proxy', 'HTTPS_PROXY', 'https_proxy', 'ALL_PROXY', 'all_proxy'):
	os.environ.pop(_var, None)

import akshare as ak
import requests
import re
import math
import pandas as pd


def get_a_share_spot():
	"""获取 A 股当前行情（含总市值），返回 DataFrame。"""
	# 使用腾讯快照批量扫描常见编号段，解析出名称/代码/总市值（单位：亿元）
	print('使用腾讯快照批量扫描股票编码以获取市值（可能需要一些时间）...')

	def generate_candidate_codes():
		codes = set()
		# 常见 A 股编码段
		for i in range(1, 4000):
			codes.add(str(i).zfill(6))
		for i in range(300000, 302000):
			codes.add(str(i))
		for i in range(600000, 604000):
			codes.add(str(i))
		for i in range(688000, 689000):
			codes.add(str(i))
		return sorted(codes)

	all_codes = generate_candidate_codes()

	records = []
	batch_size = 800
	MV_INDEX = 44
	for i in range(0, len(all_codes), batch_size):
		batch = all_codes[i:i+batch_size]
		try:
			snaps = tencent_snapshot(batch)
		except Exception as e:
			print('腾讯快照请求失败:', e)
			continue
		for code, fields in snaps.items():
			try:
				name = fields[1]
				# 市值位置推断为索引 44（单位：亿元）
				mv_raw = fields[MV_INDEX] if len(fields) > MV_INDEX else ''
				mv = None
				if mv_raw and isinstance(mv_raw, str):
					mv_raw = mv_raw.replace(',', '').strip()
					try:
						mv = float(mv_raw)
					except:
						mv = None
				if mv is None or math.isnan(mv):
					continue
				records.append({'代码': code, '名称': name, '总市值': mv})
			except Exception:
				continue
		time.sleep(0.2)

	if not records:
		raise RuntimeError('未能通过腾讯快照获取到任何市值数据')

	df = pd.DataFrame.from_records(records)
	return df


def filter_by_market_value(df, min_yi=20, max_yi=50):
	"""筛选总市值在 [min_yi, max_yi] 亿元之间，且名称不含 ST/* 的正常股票。

	参数单位：亿元（用户提供的是 20-50 亿）。
	"""
	# 查找任意包含 '市值' 的列名，尽量兼容新浪/腾讯/东财等不同列名
	mv_col = None
	for c in df.columns:
		if "市值" in c:
			mv_col = c
			break
	if mv_col is None:
		raise RuntimeError(f"未在行情表中找到包含 '市值' 的列，当前列: {list(df.columns)}")

	# 清洗并转换为数值，尽量把值转换为 '亿元' 单位
	df = df.copy()
	df[mv_col] = df[mv_col].astype(str).str.replace(',', '').str.replace('--', '')
	df[mv_col] = df[mv_col].str.extract(r"([0-9\.]+)")
	df[mv_col] = df[mv_col].astype(float)

	# 根据列名判断单位：如果列名中含 '万' 且不含 '亿'，则把万单位转换为亿元（/10000）
	colname = mv_col.lower()
	if '万' in colname and '亿' not in colname:
		df[mv_col] = df[mv_col] / 10000.0
	elif '元' in colname and '亿' not in colname and '万' not in colname:
		# 如果看起来是以元为单位，除以 1e8 转为亿元
		df[mv_col] = df[mv_col] / 1e8
	# 否则假定已为亿元单位

	# 过滤名称含 ST 或 * 的
	if '名称' in df.columns:
		mask_name = ~df['名称'].str.upper().str.contains(r'ST|\*', na=False)
	else:
		mask_name = ~df.index.to_series().astype(str).str.upper().str.contains(r'ST|\*')

	mask_mv = df[mv_col].between(min_yi, max_yi)

	result = df[mask_name & mask_mv]
	return result


def code_to_symbol(code: str) -> str:
	code = code.strip()
	if code.startswith('6'):
		return 'sh' + code
	return 'sz' + code


def tencent_snapshot(codes):
	"""通过 qt.gtimg.cn 批量获取腾讯快照，返回原始字段列表字典。

	codes: iterable of 6-digit codes (no prefix). 返回 dict: code -> list_of_fields
	"""
	if not codes:
		return {}
	# 转换为带前缀的格式 sh/ sz
	prefixed = [code_to_symbol(c) for c in codes]
	url = 'https://qt.gtimg.cn/q=' + ','.join(prefixed)
	r = requests.get(url, timeout=10)
	r.encoding = 'utf-8'
	lines = r.text.strip().splitlines()
	out = {}
	for line in lines:
		# 每行为类似 v_sh600000="...~...~..." 的格式
		m = re.match(r'v_([a-z]{2}\d{6})="(.*)";', line) or re.match(r'v_([a-z]{2}\d{6})="(.*)"', line)
		if not m:
			continue
		sym = m.group(1)
		body = m.group(2)
		fields = body.split('~')
		# 去掉前缀得到 6 位 code
		code = sym[2:]
		out[code] = fields
	return out


def fetch_and_save_daily(codes, out_dir='stock_data_daily', start_date='20240101', pause=0.5):
	os.makedirs(out_dir, exist_ok=True)
	for idx, code in enumerate(codes, 1):
		symbol = code_to_symbol(code)
		try:
			print(f"[{idx}/{len(codes)}] 下载 {code} ({symbol}) 日线，起始: {start_date}")
			df = ak.stock_zh_a_daily(symbol=symbol, start_date=start_date)
			if df is None or df.empty:
				print(f"  警告: 未获取到 {code} 的日线数据，跳过。")
			else:
				path = os.path.join(out_dir, f"{code}.csv")
				df.to_csv(path, index=False)
				print(f"  已保存: {path} (共 {len(df)} 行)")
		except Exception as e:
			print(f"  错误: 获取 {code} 时出错: {e}")
		time.sleep(pause)


def main(args):
	print("获取 A 股行情并筛选总市值在 20-50 亿元之间的正常股票...")
	spot = get_a_share_spot()
	filtered = filter_by_market_value(spot, min_yi=20, max_yi=50)
	if filtered.empty:
		print("未找到符合条件的股票。")
		return

	codes = filtered['代码'].astype(str).str.zfill(6).tolist()
	print(f"找到 {len(codes)} 支符合条件的股票，开始下载日线数据...")
	fetch_and_save_daily(codes, out_dir=args.out_dir, start_date=args.start_date, pause=args.pause)
	print("全部完成。")


if __name__ == '__main__':
	parser = argparse.ArgumentParser(description='下载 A 股市值在 20-50 亿元的股票日线数据 (从 2024-01-01 起)')
	parser.add_argument('--out-dir', default='stock_data_daily', help='日线数据保存目录')
	parser.add_argument('--start-date', default='20240101', help='起始日期，格式 YYYYMMDD')
	parser.add_argument('--pause', type=float, default=0.5, help='每次请求间隔秒数，避免被限流')
	parser.add_argument('--debug', action='store_true', help='调试模式：只获取腾讯快照并打印字段样例')
	args = parser.parse_args()
	if args.debug:
		sample = ['600000','000001','600519']
		print('Debug: 请求腾讯快照示例：', sample)
		try:
			snaps = tencent_snapshot(sample)
			for code, fields in snaps.items():
				print(code, '字段数:', len(fields))
				for i, v in enumerate(fields):
					print(f'  [{i}] {v}')
				print('-' * 40)
		except Exception as e:
			print('调试请求失败:', e)
	else:
		main(args)