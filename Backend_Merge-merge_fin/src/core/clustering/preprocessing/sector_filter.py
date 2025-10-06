"""Sector-based filtering utilities.

Functions:
- collect_sector_keys: Từ danh sách mã ngành đầu vào, tìm các nút trong Trie và toàn bộ nút con (bao gồm chính nút đó). Trả về tập khóa dạng "A-11-111".
- filter_companies_by_sectors: Lọc doanh nghiệp có mã ngành thuộc tập khóa ở trên, dựa trên company_matching.jsonl.

Lưu ý: Không còn lọc qua CSV cho mã ngành chi tiết.
"""
from __future__ import annotations

import concurrent.futures
import logging
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple, Optional

try:
    from tqdm import tqdm
except ImportError:
    # Fallback nếu không có tqdm
    def tqdm(iterable, *args, **kwargs):
        return iterable

from . import io
from .sector_trie import (
    build_adjacency_from_file,
    tokens_from_sector_id,
)

# Global configuration variables
GLOBAL_NUM_BATCHES = 4  # Số lượng batch mặc định
GLOBAL_NUM_PROCESSES = None  # Số process (None = auto detect từ CPU cores)
GLOBAL_DEBUG_MODE = False  # Debug mode cho multiprocessing

# Setup logger cho console output
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# Remove existing handlers
for handler in logger.handlers[:]:
    logger.removeHandler(handler)

# Create console handler
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.DEBUG)
formatter = logging.Formatter(
    '[%(asctime)s] %(levelname)s - %(message)s',
    datefmt='%H:%M:%S'
)
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)
logger.propagate = False  # Ngăn duplicate logs


def _bfs_descendants(adj: Dict, start_key: str) -> Set[str]:
    """BFS trên đồ thị con để lấy tất cả key con (kể cả chính nó).

    Key là chuỗi "-" nối các token, ví dụ: "A-11-111". Với key rỗng (root) sẽ trả về rỗng.
    """
    if not start_key:
        return set()
    children = adj.get("children", {})
    out: Set[str] = set()
    stack: List[str] = [start_key]
    while stack:
        key = stack.pop()
        if key in out:
            continue
        out.add(key)
        for child_tok in children.get(key, []) or []:
            nxt = f"{key}-{child_tok}" if key else child_tok
            stack.append(nxt)
    return out


def collect_sector_keys(sector_ids: Iterable[str], names_json_path: Optional[Path] = None) -> Set[str]:
    """Từ danh sách mã ngành (ví dụ: ["A", "C", "A1111"]) trả về tất cả key các nút phù hợp
    và toàn bộ hậu duệ của chúng trong Trie (bao gồm chính các nút input).

    - Hỗ trợ mã dạng có gạch "-" (A-11-111), hoặc gộp chữ+số (A1111), hoặc chỉ chữ (A).
    - Nếu mã không khớp với Trie thì bỏ qua.

    Trả về: set các key dạng "A-11-111".
    """
    names_json = names_json_path or io.names_json_path()
    adj = build_adjacency_from_file(names_json)

    collected: Set[str] = set()
    for raw in sector_ids:
        s = (raw or "").strip()
        if not s:
            continue
        tokens = tokens_from_sector_id(s)
        if not tokens:
            continue
        start_key = "-".join(tokens)
        # Nếu nút không tồn tại trong đồ thị, _bfs_descendants sẽ chỉ trả về tập rỗng.
        # Ở đây vẫn thêm chính nút nếu nó có trong children map như root child.
        # Sử dụng BFS để lấy hết hậu duệ.
        desc = _bfs_descendants(adj, start_key)
        # Nếu không có hậu duệ (lá hoặc đường không tồn tại), ta vẫn muốn giữ chính key nếu tồn tại
        # Kiểm tra tồn tại đơn giản: key có trong adj["nodes"].
        nodes = adj.get("nodes") or set()
        if start_key in nodes:
            desc.add(start_key)
        collected.update(desc)
    return collected


def _load_company_matches() -> Dict[str, List[str]]:
    """Đọc company_matching.jsonl -> map taxcode -> list các path key (chuỗi "A-11-111")."""
    path = io.company_matching_jsonl_path()
    result: Dict[str, List[str]] = {}
    for item in io.iter_jsonl(path) or []:
        tax = str(item.get("taxcode", "")).strip()
        matches = item.get("matches") or []
        norm = [str(m).strip() for m in matches if str(m).strip()]
        if tax and norm:
            result[tax] = norm
    return result


def set_multiprocessing_config(num_batches: int = 4, num_processes: Optional[int] = None, debug_mode: bool = False) -> None:
    """Thiết lập cấu hình multiprocessing global.
    
    Args:
        num_batches: Số lượng batch để chia dữ liệu
        num_processes: Số process sử dụng (None = auto detect)
        debug_mode: Bật/tắt debug logging
    """
    global GLOBAL_NUM_BATCHES, GLOBAL_NUM_PROCESSES, GLOBAL_DEBUG_MODE
    GLOBAL_NUM_BATCHES = max(1, num_batches)
    GLOBAL_NUM_PROCESSES = num_processes
    GLOBAL_DEBUG_MODE = debug_mode
    
    # Cập nhật log level
    if debug_mode:
        logger.setLevel(logging.DEBUG)
        logger.debug(f"✅ Debug mode enabled - Batches: {GLOBAL_NUM_BATCHES}, Processes: {GLOBAL_NUM_PROCESSES}")
    else:
        logger.setLevel(logging.INFO)


def get_multiprocessing_config() -> Tuple[int, Optional[int], bool]:
    """Lấy cấu hình multiprocessing hiện tại.
    
    Returns:
        Tuple (num_batches, num_processes, debug_mode)
    """
    return GLOBAL_NUM_BATCHES, GLOBAL_NUM_PROCESSES, GLOBAL_DEBUG_MODE


def _debug_log(message: str, level: str = "debug") -> None:
    """Log debug message nếu debug mode được bật."""
    if GLOBAL_DEBUG_MODE:
        if level == "info":
            logger.info(message)
        elif level == "warning":
            logger.warning(message)
        elif level == "error":
            logger.error(message)
        else:
            logger.debug(message)


def _print_progress(message: str, force: bool = False) -> None:
    """Print progress messages; always show if force=True or debug mode is enabled."""
    if force or GLOBAL_DEBUG_MODE:
        print(message)
        sys.stdout.flush()


def _set_single_thread_mode() -> None:
    """Thiết lập single thread mode để tránh memory leak của KMeans trên Windows."""
    try:
        # Lưu giá trị OMP_NUM_THREADS hiện tại
        original_omp = os.environ.get('OMP_NUM_THREADS')
        
        # Thiết lập OMP_NUM_THREADS=1 để tránh memory leak
        os.environ['OMP_NUM_THREADS'] = '1'
        
        _debug_log(f"🔧 Set OMP_NUM_THREADS=1 (was: {original_omp})")
        
        return original_omp
    except Exception as e:
        _debug_log(f"⚠️ Failed to set OMP_NUM_THREADS: {e}", "warning")
        return None


def _restore_thread_mode(original_omp: Optional[str]) -> None:
    """Khôi phục OMP_NUM_THREADS về giá trị ban đầu."""
    try:
        if original_omp is not None:
            os.environ['OMP_NUM_THREADS'] = original_omp
            _debug_log(f"🔧 Restored OMP_NUM_THREADS={original_omp}")
        elif 'OMP_NUM_THREADS' in os.environ:
            del os.environ['OMP_NUM_THREADS']
            _debug_log("🔧 Removed OMP_NUM_THREADS")
    except Exception as e:
        _debug_log(f"⚠️ Failed to restore OMP_NUM_THREADS: {e}", "warning")


def _process_company_batch_for_sector_matches(batch_data: Tuple[List[Tuple[str, List[str]]], Set[str], int]) -> Dict[str, any]:
    """Xử lý một batch các công ty để tìm matches với sector keys.
    
    Args:
        batch_data: Tuple chứa (batch_companies, targets, batch_id)
    
    Returns:
        Dict chứa results và debug info
    """
    batch_companies, targets, batch_id = batch_data
    results = []
    
    # Debug info
    start_time = time.time()
    process_id = os.getpid()
    
    matches_found = 0
    for tax, paths in batch_companies:
        for k in paths:
            if k in targets:
                results.append({"taxcode": tax, "sector_key": k})
                matches_found += 1
                break  # Chỉ lấy match đầu tiên cho mỗi company
    
    end_time = time.time()
    processing_time = end_time - start_time
    
    return {
        "results": results,
        "debug_info": {
            "batch_id": batch_id,
            "process_id": process_id,
            "companies_processed": len(batch_companies),
            "matches_found": matches_found,
            "processing_time": processing_time,
            "start_time": start_time,
            "end_time": end_time
        }
    }


def filter_companies_by_sectors(
    sector_ids: Iterable[str],
    names_json_path: Optional[Path] = None,
    use_multiprocessing: bool = True,
    num_batches: Optional[int] = None,
    num_processes: Optional[int] = None,
) -> List[Dict[str, str]]:
    """Lọc doanh nghiệp có mã ngành thuộc các cây con của danh sách sector_ids.

    Args:
        sector_ids: Danh sách mã ngành cần lọc
        names_json_path: Đường dẫn đến file names.json
        use_multiprocessing: Có sử dụng multiprocessing hay không
        num_batches: Số lượng batch (None = sử dụng global config)
        num_processes: Số process sử dụng (None = sử dụng global config hoặc auto detect)

    Returns:
        List các dict: { taxcode, sector_key } trong đó sector_key là path key "A-11-111" phù hợp.

    Nguồn dữ liệu: sử dụng company_matching.jsonl.
    """
    start_time = time.time()
    sector_list = list(sector_ids)
    _print_progress(f"🚀 Starting company filtering with {len(sector_list)} sector IDs", force=True)
    
    names_json = names_json_path or io.names_json_path()
    targets = collect_sector_keys(sector_list, names_json_path=names_json)
    if not targets:
        _print_progress("❌ No targets found after collecting sector keys", force=True)
        return []
    
    _print_progress(f"🎯 Collected {len(targets)} target sector keys", force=True)

    match_map = _load_company_matches()
    if not match_map:
        _print_progress("❌ No company matches found", force=True)
        return []

    # Chuyển dict thành list các tuple để dễ chia batch
    company_items = list(match_map.items())
    _print_progress(f"📊 Loaded {len(company_items)} companies from match map", force=True)
    
    # Sử dụng global config nếu không được chỉ định
    if num_batches is None:
        num_batches = GLOBAL_NUM_BATCHES
    if num_processes is None:
        num_processes = GLOBAL_NUM_PROCESSES
        
    # Tính batch_size dựa trên số lượng batch
    batch_size = max(1, len(company_items) // num_batches) if num_batches > 0 else len(company_items)
    _print_progress(f"⚙️ Config - Batches: {num_batches}, Processes: {num_processes}, Batch size: {batch_size}", force=True)
    
    if not use_multiprocessing or len(company_items) < num_batches:
        # Xử lý tuần tự nếu không dùng multiprocessing hoặc dữ liệu nhỏ
        _print_progress("🔄 Using sequential processing", force=True)
        
        # Thiết lập single thread mode cho sequential processing
        _set_single_thread_mode()
        
        results = []
        matches_found = 0
        for tax, paths in company_items:
            for k in paths:
                if k in targets:
                    results.append({"taxcode": tax, "sector_key": k})
                    matches_found += 1
                    break
        
        end_time = time.time()
        _print_progress(f"✅ Sequential processing completed - Found {matches_found} matches in {end_time - start_time:.3f}s", force=True)
        return results

    # ==========================================================================
    # MULTIPROCESSING WITH PROGRESS BAR (tương tự training function)
    # ==========================================================================
    
    # Chia thành các batch với batch_id
    _print_progress(f"📦 Creating {num_batches} batches...", force=True)
    batches = []
    for i in range(0, len(company_items), batch_size):
        batch = company_items[i:i + batch_size]
        batch_id = i // batch_size + 1
        batches.append((batch, targets, batch_id))
    
    # Xử lý song song với progress bar
    if num_processes is None:
        num_processes = min(mp.cpu_count(), len(batches))
    
    _print_progress(f"🔄 Starting multiprocessing with {num_processes} processes", force=True)
    print("=" * 70)
    
    results = []
    total_matches = 0
    batch_stats = []
    
    try:
        mp_start_time = time.time()
        
        with concurrent.futures.ProcessPoolExecutor(max_workers=num_processes) as executor:
            # CREATE MAPPING DICTIONARY
            future_to_batch = {
                executor.submit(_process_company_batch_for_sector_matches, batch_data): batch_data[2]  # batch_id
                for batch_data in batches
            }
            
            # Progress bar
            pbar = tqdm(concurrent.futures.as_completed(future_to_batch.keys()),
                       total=len(batches),
                       desc="� Processing company batches")
            
            for future in pbar:
                batch_id = future_to_batch[future]
                
                try:
                    # Get results from worker
                    batch_result = future.result()
                    
                    if isinstance(batch_result, dict) and "results" in batch_result:
                        batch_results = batch_result["results"]
                        debug_info = batch_result.get("debug_info", {})
                        
                        results.extend(batch_results)
                        batch_stats.append(debug_info)
                        
                        matches_found = debug_info.get("matches_found", 0)
                        processing_time = debug_info.get("processing_time", 0)
                        process_id = debug_info.get("process_id", "N/A")
                        
                        total_matches += matches_found
                        
                        # UPDATE PROGRESS BAR
                        postfix_info = f"matches={matches_found}, time={processing_time:.3f}s, PID={process_id}, total={total_matches}"
                        pbar.set_postfix_str(postfix_info)
                        
                    else:
                        # Fallback for unexpected format
                        results.extend(batch_result)
                        
                except Exception as exc:
                    tqdm.write(f"❌ Batch {batch_id} generated an error: {exc}")
        
        mp_end_time = time.time()
        mp_processing_time = mp_end_time - mp_start_time
        
        # SAU KHI MULTIPROCESSING HOÀN THÀNH: Thiết lập single thread cho KMeans
        _set_single_thread_mode()
        
        # Summary
        print("\n" + "=" * 70)
        _print_progress("✅ MULTIPROCESSING COMPLETE!", force=True)
        _print_progress(f"   - Total matches found: {total_matches}", force=True)
        _print_progress(f"   - Total processing time: {mp_processing_time:.3f}s", force=True)
        _print_progress(f"   - Average time per batch: {mp_processing_time/len(batches):.3f}s", force=True)
        
        if GLOBAL_DEBUG_MODE and batch_stats:
            _print_progress("📊 BATCH DETAILS:", force=True)
            for stat in batch_stats:
                _print_progress(f"   - Batch {stat.get('batch_id', 'N/A')}: PID {stat.get('process_id', 'N/A')}, "
                                f"Matches: {stat.get('matches_found', 0)}, "
                                f"Time: {stat.get('processing_time', 0):.3f}s", force=True)
        
        print("=" * 70)
            
    except Exception as e:
        # Fallback về xử lý tuần tự nếu multiprocessing thất bại
        _print_progress(f"❌ Multiprocessing failed: {str(e)}", force=True)
        _print_progress("🔄 Falling back to sequential processing", force=True)
        
        # Thiết lập single thread mode ngay khi fallback
        _set_single_thread_mode()
        
        results = []
        for tax, paths in company_items:
            for k in paths:
                if k in targets:
                    results.append({"taxcode": tax, "sector_key": k})
                    break

    end_time = time.time()
    total_time = end_time - start_time
    _print_progress(f"🏁 Company filtering completed - Total time: {total_time:.3f}s, Results: {len(results)}", force=True)
    return results
__all__ = [
    "collect_sector_keys",
    "filter_companies_by_sectors",
    "set_multiprocessing_config",
    "get_multiprocessing_config",
    "GLOBAL_NUM_BATCHES",
    "GLOBAL_NUM_PROCESSES",
    "GLOBAL_DEBUG_MODE",
]
