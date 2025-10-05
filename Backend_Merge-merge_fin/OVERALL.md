I'll read through the entire merged_backend directory to understand its structure and contents. Let me start by exploring the main files and then dive into the source code.


[5 tools called]

Now let me read the configuration and requirements files:


[4 tools called]

Now let me read the API routes files:


[5 tools called]

Now let me read the core services and infrastructure files:


[5 tools called]

Let me continue reading the remaining core files:


[5 tools called]

Now let me read the utility files and test files:


[5 tools called]

Let me read the test files to understand the testing structure:


[6 tools called]

Now let me create a comprehensive summary of the merged_backend structure and functionality:


[1 tool called]

## Tổng quan về merged_backend

Tôi đã đọc toàn bộ codebase của `merged_backend` và đây là phân tích chi tiết:

### 🏗️ **Kiến trúc tổng thể**

`merged_backend` là một unified backend service được merge từ `backend_cluster` và `backend_tier`, cung cấp đầy đủ chức năng clustering và tiering cho hệ thống phân tích doanh nghiệp.

### 📁 **Cấu trúc thư mục**

```
merged_backend/
├── src/
│   ├── api/                    # API endpoints và routing
│   │   ├── routes.py          # Main Flask routes (unified)
│   │   ├── routes_cluster.py  # Clustering-specific routes (legacy)
│   │   ├── routes_tiers.py    # Tiering-specific routes (legacy)
│   │   ├── schemas.py         # Request/response schemas
│   │   └── dependencies.py    # API dependencies
│   ├── core/                  # Core business logic
│   │   ├── clustering/        # Clustering services
│   │   │   ├── kmeans_service.py
│   │   │   └── metrics_service.py
│   │   ├── tiering/           # Tiering services
│   │   │   ├── tiers_service.py
│   │   │   └── normalization_service.py
│   │   └── pipeline/          # Data processing pipeline
│   │       ├── pipeline_service.py
│   │       └── preprocessing_service.py
│   ├── infra/                 # Infrastructure layer
│   │   ├── storage/           # Data storage utilities
│   │   │   ├── csv_reader.py
│   │   │   └── file_storage.py
│   │   └── exporters/         # Data export utilities
│   │       ├── csv_exporter.py
│   │       └── json_exporter.py
│   ├── utils/                 # Utility functions
│   │   ├── logger.py          # Logging utilities
│   │   └── validators.py      # Request validation
│   ├── preprocessing/         # Data preprocessing
│   │   ├── build_matrices.py
│   │   └── sector_filter.py
│   ├── data_structure/        # Data structures
│   │   └── sector_trie.py
│   ├── tests/                 # Test suites
│   │   ├── unit/              # Unit tests
│   │   ├── integration/       # Integration tests
│   │   └── e2e/               # End-to-end tests
│   ├── config.py              # Configuration
│   └── main.py                # Application entry point
├── data/                      # Data files
│   ├── all_data/              # Sector CSV files (A.csv, B.csv, ...)
│   └── data_cluster/          # Clustering data files
├── requirements.txt           # Dependencies
├── README.md                  # Documentation
├── API.md                     # API documentation
└── WHATFILESDO.md            # File structure documentation
```

### 🔧 **Chức năng chính**

#### 1. **Clustering Pipeline** (từ backend_cluster)
- **Embedding Matrix Construction**: Xây dựng ma trận V (sector embeddings) và Q (scale vectors)
- **Preprocessing**: Lọc theo sector, năm, xử lý dữ liệu thiếu
- **KMeans Clustering**: Clustering với multiple k values
- **Metrics Computation**: Silhouette, Calinski-Harabasz, Davies-Bouldin scores
- **Company Enrichment**: Bổ sung thông tin doanh nghiệp từ CSV
- **KNN Classification**: Phân loại doanh nghiệp mới dựa trên models đã train

#### 2. **Tiering System** (từ backend_tier)
- **Feature Normalization**: Chuẩn hóa Min-Max cho single features
- **Tier Computation**: Tính toán tiers T1-T8 dựa trên KMeans clustering
- **Sector-based Scoring**: Scoring theo sector và cluster
- **Value-to-Tier Mapping**: Chuyển đổi giá trị thành tier labels
- **Caching**: Cache tiers để tối ưu performance

### 🌐 **API Endpoints**

#### **Clustering Endpoints**
- `POST /cluster/run`: Chạy clustering pipeline hoàn chỉnh
- `POST /classify/companies`: Phân loại doanh nghiệp bằng KNN

#### **Processing Endpoints**  
- `POST /process`: Xử lý CSV file cho single-feature clustering
- `POST /process-json`: Xử lý JSON data cho single-feature clustering

#### **Tiering Endpoints**
- `POST /tiers/all`: Tính tiers cho toàn bộ dữ liệu
- `POST /tiers/cluster`: Tính tiers cho cluster cụ thể
- `GET /indicator`: Lấy danh sách indicators
- `POST /score`: Chuyển đổi feature values thành tier labels

#### **Utility Endpoints**
- `GET /meta`: Health check

### 🏛️ **Thiết kế OOP và SOLID**

#### **Nguyên tắc thiết kế**
- **Single Responsibility**: Mỗi class chỉ có một nhiệm vụ cụ thể
- **Open/Closed**: Dễ dàng mở rộng mà không cần sửa đổi code hiện tại
- **Liskov Substitution**: Các service có thể thay thế lẫn nhau
- **Interface Segregation**: Interface được tách biệt rõ ràng
- **Dependency Inversion**: Phụ thuộc vào abstraction, không phải concrete class

#### **Service Architecture**
- **KMeansService**: Xử lý KMeans clustering operations
- **MetricsService**: Tính toán clustering quality metrics
- **TiersService**: Quản lý tier computation và caching
- **PipelineService**: Điều phối data processing pipeline
- **CSVReader**: Đọc CSV files với auto delimiter detection
- **FileStorage**: Quản lý temporary file storage
- **CSVExporter/JSONExporter**: Export data với proper formatting

### ⚙️ **Configuration System**

#### **ClusteringConfig**
- Feature mappings (Vietnamese descriptions)
- Good/Bad mappings cho tiering
- Default paths và parameters
- Clustering algorithms settings

#### **Feature Categories**
- **features_for_all**: 15 indicators cho sector-wide analysis
- **features_for_cluster**: 25 indicators cho cluster-specific analysis

### �� **Testing Structure**

- **Unit Tests**: Test từng component riêng biệt
- **Integration Tests**: Test tương tác giữa các components  
- **E2E Tests**: Test toàn bộ API endpoints

### 📊 **Data Flow**

1. **Input**: CSV files hoặc JSON data
2. **Preprocessing**: Sector filtering, year filtering, data cleaning
3. **Clustering**: KMeans với multiple k values
4. **Metrics**: Quality assessment
5. **Enrichment**: Company data integration
6. **Tiering**: T1-T8 tier computation
7. **Output**: Structured JSON/CSV responses

### 🚀 **Performance Features**

- **Caching**: Tier computation caching
- **Lazy Loading**: Load data only when needed
- **Memory Management**: Proper cleanup of temporary files
- **Batch Processing**: Process multiple items efficiently

### 🔧 **Dependencies**

- **Flask**: Web framework
- **scikit-learn**: Machine learning algorithms
- **pandas**: Data manipulation
- **numpy**: Numerical computing
- **flask-cors**: CORS support

### 📝 **Documentation**

- **README.md**: Comprehensive setup và usage guide
- **API.md**: Detailed API documentation với examples
- **WHATFILESDO.md**: File structure explanation
- **Code comments**: Extensive inline documentation

### 🎯 **Key Strengths**

1. **Unified Architecture**: Kết hợp clustering và tiering trong một service
2. **SOLID Principles**: Clean, maintainable code structure
3. **Comprehensive API**: Full-featured REST API
4. **Robust Error Handling**: Proper exception handling và validation
5. **Performance Optimization**: Caching và efficient data processing
6. **Extensive Testing**: Multi-level testing strategy
7. **Production Ready**: CI/CD integration và Docker support


[1 tool called]

Đây là tổng quan hoàn chỉnh về `merged_backend` - một unified backend service được thiết kế theo chuẩn OOP và SOLID principles, cung cấp đầy đủ chức năng clustering và tiering cho hệ thống phân tích doanh nghiệp. Codebase được tổ chức rất tốt với separation of concerns rõ ràng, comprehensive testing, và production-ready features.