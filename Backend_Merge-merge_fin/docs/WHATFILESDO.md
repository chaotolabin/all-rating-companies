# File Structure and Responsibilities

## Tổng quan

Tài liệu này mô tả chi tiết cấu trúc thư mục và trách nhiệm của từng file trong hệ thống `merged_backend`. Hệ thống được thiết kế theo nguyên tắc OOP và SOLID, với separation of concerns rõ ràng.

## Cấu trúc thư mục

```
merged_backend/
├── src/                          # Source code chính
│   ├── api/                      # API layer - xử lý HTTP requests/responses
│   ├── core/                     # Core business logic
│   ├── infra/                    # Infrastructure layer - utilities và storage
│   ├── utils/                    # Utility functions
│   ├── data_structure/           # Data structures và algorithms
│   ├── tests/                    # Test suites
│   ├── config.py                 # Configuration management
│   └── main.py                   # Application entry point
├── data/                         # Data files
├── docs/                         # Documentation
├── requirements.txt              # Python dependencies
├── pyproject.toml               # Project configuration
└── README.md                    # Project overview
```

## Chi tiết từng thư mục và file

### 📁 `src/api/` - API Layer

**Trách nhiệm**: Xử lý HTTP requests, validation, và responses. Đây là entry point của ứng dụng.

#### `routes.py`
- **Chức năng**: Main Flask routes cho unified backend service
- **Trách nhiệm**:
  - Định nghĩa tất cả API endpoints
  - Khởi tạo và cấu hình Flask app
  - Xử lý request/response cycle
  - Error handling và logging
- **Endpoints**:
  - `GET /meta`: Health check
  - `POST /cluster/run`: Clustering pipeline
  - `POST /classify/companies`: KNN classification
  - `POST /process`: Single-feature CSV processing
  - `POST /process-json`: Single-feature JSON processing
  - `POST /tiers/all`: Compute tiers for all data
  - `POST /tiers/cluster`: Compute tiers for specific cluster
  - `GET /indicator`: Get available indicators
  - `POST /score`: Convert values to tier labels

#### `schemas.py`
- **Chức năng**: Request/response data schemas
- **Trách nhiệm**: Định nghĩa cấu trúc dữ liệu cho API

#### `dependencies.py`
- **Chức năng**: API dependencies và middleware
- **Trách nhiệm**: Dependency injection và shared resources

### 📁 `src/core/` - Core Business Logic

**Trách nhiệm**: Chứa tất cả business logic chính của ứng dụng, được tổ chức theo domain.

#### `src/core/clustering/` - Clustering Domain

##### `kmeans_service.py`
- **Chức năng**: KMeans clustering operations
- **Trách nhiệm**:
  - Thực hiện KMeans clustering với scikit-learn
  - Hỗ trợ MiniBatchKMeans cho datasets lớn
  - Validation input data
  - Trả về clustering results với metrics

##### `metrics_service.py`
- **Chức năng**: Clustering quality metrics
- **Trách nhiệm**:
  - Tính toán Silhouette, Calinski-Harabasz, Davies-Bouldin scores
  - So sánh và chọn best k value
  - Đánh giá chất lượng clustering

##### `clustering_service.py`
- **Chức năng**: High-level clustering operations
- **Trách nhiệm**:
  - Orchestrate toàn bộ clustering pipeline
  - Validate request parameters
  - Coordinate giữa preprocessing, clustering, và enrichment
  - Build response objects

##### `classification_service.py`
- **Chức năng**: KNN-based company classification
- **Trách nhiệm**:
  - Train KNN models cho từng sector
  - Classify companies mới dựa trên pre-trained models
  - Handle feature preparation và prediction
  - Manage model caching

#### `src/core/tiering/` - Tiering Domain

##### `tiers_service.py`
- **Chức năng**: Tier computation và management
- **Trách nhiệm**:
  - Compute tier ranges từ values sử dụng KMeans
  - Cache tier computations để tối ưu performance
  - Convert values thành tier labels
  - Handle sector-specific và cluster-specific tiering

##### `normalization_service.py`
- **Chức năng**: Data normalization
- **Trách nhiệm**:
  - Min-Max normalization cho features
  - Handle missing values và outliers
  - Prepare data cho clustering

#### `src/core/pipeline/` - Data Processing Pipeline

##### `pipeline_service.py`
- **Chức năng**: Main data processing pipeline
- **Trách nhiệm**:
  - Orchestrate toàn bộ data processing workflow
  - Coordinate giữa preprocessing, clustering, và enrichment
  - Handle company data enrichment
  - Export results

##### `preprocessing_service.py`
- **Chức năng**: Data preprocessing
- **Trách nhiệm**:
  - Load và clean data từ CSV files
  - Apply sector và year filters
  - Build embedding matrices (V và Q)
  - PCA dimensionality reduction

#### `src/core/models/` - Data Models

##### `cluster_model.py`
- **Chức năng**: Clustering data models
- **Trách nhiệm**: Định nghĩa data structures cho clustering results

##### `tier_model.py`
- **Chức năng**: Tiering data models
- **Trách nhiệm**: Định nghĩa data structures cho tiering results

### 📁 `src/infra/` - Infrastructure Layer

**Trách nhiệm**: Cung cấp infrastructure services như storage, export, và utilities.

#### `src/infra/storage/` - Storage Services

##### `csv_reader.py`
- **Chức năng**: CSV file reading utilities
- **Trách nhiệm**:
  - Auto-detect CSV delimiters
  - Read single files hoặc entire folders
  - Handle encoding và parsing errors
  - Validate required columns

##### `file_storage.py`
- **Chức năng**: File storage management
- **Trách nhiệm**:
  - Save temporary files
  - Clean up temporary files
  - Handle file operations safely

#### `src/infra/exporters/` - Export Services

##### `csv_exporter.py`
- **Chức năng**: CSV export utilities
- **Trách nhiệm**:
  - Convert data structures thành CSV format
  - Handle encoding và formatting
  - Support custom field names

##### `json_exporter.py`
- **Chức năng**: JSON export utilities
- **Trách nhiệm**:
  - Convert data structures thành JSON format
  - Handle serialization
  - Support custom formatting

### 📁 `src/utils/` - Utility Functions

**Trách nhiệm**: Shared utility functions và helpers.

#### `validators.py`
- **Chức năng**: Request validation utilities
- **Trách nhiệm**:
  - Validate API request parameters
  - Type checking và range validation
  - Error message generation

#### `logger.py`
- **Chức năng**: Logging utilities
- **Trách nhiệm**:
  - Configure logging system
  - Provide consistent logging interface
  - Handle log formatting và output

### 📁 `src/data_structure/` - Data Structures

**Trách nhiệm**: Custom data structures và algorithms.

#### `sector_trie.py`
- **Chức năng**: Sector hierarchy data structure
- **Trách nhiệm**:
  - Represent sector tree structure
  - Support efficient sector lookups
  - Handle sector path operations

### 📁 `src/tests/` - Test Suites

**Trách nhiệm**: Comprehensive testing cho toàn bộ hệ thống.

#### `src/tests/unit/` - Unit Tests
- **`test_kmeans.py`**: Test KMeans clustering logic
- **`test_tiers.py`**: Test tiering computations
- **`test_sector_trie.py`**: Test sector data structure

#### `src/tests/integration/` - Integration Tests
- **`test_clustering_pipeline.py`**: Test end-to-end clustering
- **`test_pipeline.py`**: Test data processing pipeline

#### `src/tests/e2e/` - End-to-End Tests
- **`test_api.py`**: Test API endpoints

### 📁 Configuration Files

#### `config.py`
- **Chức năng**: Application configuration
- **Trách nhiệm**:
  - Define feature mappings (Vietnamese descriptions)
  - Configure clustering parameters
  - Set default paths và settings
  - Define good/bad mappings cho tiering

#### `main.py`
- **Chức năng**: Application entry point
- **Trách nhiệm**:
  - Initialize Flask application
  - Set environment variables
  - Start development server

### 📁 Data Files

#### `data/all_data/`
- **Chức năng**: Sector-specific CSV files (A.csv, B.csv, ..., T.csv)
- **Trách nhiệm**: Chứa dữ liệu doanh nghiệp theo từng sector

#### `data/data_cluster/`
- **Chức năng**: Clustering-related data files
- **Trách nhiệm**:
  - `company_matching.jsonl`: Mapping giữa taxcode và sector paths
  - `embedding.txt`: Sector embeddings
  - `name.txt`: Sector names
  - `names.json`: Sector names tree

## Nguyên tắc thiết kế

### 1. **Single Responsibility Principle (SRP)**
- Mỗi class chỉ có một lý do để thay đổi
- Ví dụ: `KMeansService` chỉ handle KMeans clustering, `TiersService` chỉ handle tiering

### 2. **Open/Closed Principle (OCP)**
- Code mở cho extension, đóng cho modification
- Ví dụ: Có thể thêm clustering algorithms mới mà không sửa code hiện tại

### 3. **Liskov Substitution Principle (LSP)**
- Các service có thể thay thế lẫn nhau
- Ví dụ: Có thể swap `KMeansService` với `DBSCANService`

### 4. **Interface Segregation Principle (ISP)**
- Interface được tách biệt rõ ràng
- Ví dụ: `CSVReader` chỉ handle CSV operations, `JSONExporter` chỉ handle JSON export

### 5. **Dependency Inversion Principle (DIP)**
- Phụ thuộc vào abstraction, không phải concrete class
- Ví dụ: Services inject dependencies thông qua constructor

## Data Flow

1. **Request** → `routes.py` (API layer)
2. **Validation** → `validators.py` (Utility layer)
3. **Business Logic** → `core/` services (Business layer)
4. **Data Access** → `infra/` services (Infrastructure layer)
5. **Response** → `routes.py` (API layer)

## Performance Considerations

- **Caching**: Tier computations được cache trong `TiersService`
- **Lazy Loading**: Data chỉ load khi cần thiết
- **Memory Management**: Temporary files được cleanup tự động
- **Batch Processing**: Process multiple items efficiently

## Error Handling

- **Validation Errors**: Handled ở API layer với proper HTTP status codes
- **Business Logic Errors**: Handled ở service layer với detailed error messages
- **Infrastructure Errors**: Handled ở infrastructure layer với fallback mechanisms

## Testing Strategy

- **Unit Tests**: Test từng component riêng biệt
- **Integration Tests**: Test tương tác giữa các components
- **E2E Tests**: Test toàn bộ API endpoints
- **Mocking**: External dependencies được mock trong tests

## Maintenance Guidelines

1. **Adding New Features**: Tạo service mới trong `core/` domain tương ứng
2. **Modifying APIs**: Update `routes.py` và `schemas.py`
3. **Changing Data Models**: Update models trong `core/models/`
4. **Adding Tests**: Tạo test files trong `tests/` với naming convention phù hợp
5. **Configuration Changes**: Update `config.py` với proper validation

## Security Considerations

- **Input Validation**: Tất cả inputs được validate ở API layer
- **Error Messages**: Không expose sensitive information trong error messages
- **File Operations**: Temporary files được cleanup và secure
- **Dependencies**: External dependencies được version-locked trong `requirements.txt`
