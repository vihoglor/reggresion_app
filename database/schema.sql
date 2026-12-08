PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS Dataset (
    dataset_id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    description TEXT,
    topic TEXT,
    source_filename TEXT NOT NULL,
    source_path TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS Feature (
    feature_id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id INTEGER NOT NULL,
    position INTEGER NOT NULL CHECK(position BETWEEN 1 AND 100),
    source_column TEXT NOT NULL,
    display_name TEXT NOT NULL,
    data_type TEXT NOT NULL,
    semantic_type TEXT NOT NULL,
    description TEXT,
    UNIQUE(dataset_id, position),
    UNIQUE(feature_id, dataset_id),
    FOREIGN KEY(dataset_id) REFERENCES Dataset(dataset_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS DataVersion (
    version_id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id INTEGER NOT NULL,
    version_type TEXT NOT NULL,
    name TEXT NOT NULL,
    file_path TEXT NOT NULL,
    row_count INTEGER NOT NULL DEFAULT 0,
    feature_count INTEGER NOT NULL DEFAULT 0,
    numeric_feature_count INTEGER NOT NULL DEFAULT 0,
    categorical_feature_count INTEGER NOT NULL DEFAULT 0,
    duplicate_count INTEGER NOT NULL DEFAULT 0,
    UNIQUE(version_id, dataset_id),
    FOREIGN KEY(dataset_id) REFERENCES Dataset(dataset_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS Observation (
    observation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    version_id INTEGER NOT NULL,
    factor_1 NUMERIC, factor_2 NUMERIC, factor_3 NUMERIC, factor_4 NUMERIC, factor_5 NUMERIC,
    factor_6 NUMERIC, factor_7 NUMERIC, factor_8 NUMERIC, factor_9 NUMERIC, factor_10 NUMERIC,
    factor_11 NUMERIC, factor_12 NUMERIC, factor_13 NUMERIC, factor_14 NUMERIC, factor_15 NUMERIC,
    factor_16 NUMERIC, factor_17 NUMERIC, factor_18 NUMERIC, factor_19 NUMERIC, factor_20 NUMERIC,
    factor_21 NUMERIC, factor_22 NUMERIC, factor_23 NUMERIC, factor_24 NUMERIC, factor_25 NUMERIC,
    factor_26 NUMERIC, factor_27 NUMERIC, factor_28 NUMERIC, factor_29 NUMERIC, factor_30 NUMERIC,
    factor_31 NUMERIC, factor_32 NUMERIC, factor_33 NUMERIC, factor_34 NUMERIC, factor_35 NUMERIC,
    factor_36 NUMERIC, factor_37 NUMERIC, factor_38 NUMERIC, factor_39 NUMERIC, factor_40 NUMERIC,
    factor_41 NUMERIC, factor_42 NUMERIC, factor_43 NUMERIC, factor_44 NUMERIC, factor_45 NUMERIC,
    factor_46 NUMERIC, factor_47 NUMERIC, factor_48 NUMERIC, factor_49 NUMERIC, factor_50 NUMERIC,
    factor_51 NUMERIC, factor_52 NUMERIC, factor_53 NUMERIC, factor_54 NUMERIC, factor_55 NUMERIC,
    factor_56 NUMERIC, factor_57 NUMERIC, factor_58 NUMERIC, factor_59 NUMERIC, factor_60 NUMERIC,
    factor_61 NUMERIC, factor_62 NUMERIC, factor_63 NUMERIC, factor_64 NUMERIC, factor_65 NUMERIC,
    factor_66 NUMERIC, factor_67 NUMERIC, factor_68 NUMERIC, factor_69 NUMERIC, factor_70 NUMERIC,
    factor_71 NUMERIC, factor_72 NUMERIC, factor_73 NUMERIC, factor_74 NUMERIC, factor_75 NUMERIC,
    factor_76 NUMERIC, factor_77 NUMERIC, factor_78 NUMERIC, factor_79 NUMERIC, factor_80 NUMERIC,
    factor_81 NUMERIC, factor_82 NUMERIC, factor_83 NUMERIC, factor_84 NUMERIC, factor_85 NUMERIC,
    factor_86 NUMERIC, factor_87 NUMERIC, factor_88 NUMERIC, factor_89 NUMERIC, factor_90 NUMERIC,
    factor_91 NUMERIC, factor_92 NUMERIC, factor_93 NUMERIC, factor_94 NUMERIC, factor_95 NUMERIC,
    factor_96 NUMERIC, factor_97 NUMERIC, factor_98 NUMERIC, factor_99 NUMERIC, factor_100 NUMERIC,
    UNIQUE(observation_id, version_id),
    FOREIGN KEY(version_id) REFERENCES DataVersion(version_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS Task (
    task_id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id INTEGER NOT NULL,
    target_feature_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    problem_statement TEXT,
    executor TEXT,
    prediction_moment TEXT,
    UNIQUE(task_id, dataset_id),
    FOREIGN KEY(dataset_id) REFERENCES Dataset(dataset_id) ON DELETE CASCADE,
    FOREIGN KEY(target_feature_id, dataset_id) REFERENCES Feature(feature_id, dataset_id)
);

CREATE TABLE IF NOT EXISTS FeatureStats (
    stats_id INTEGER PRIMARY KEY AUTOINCREMENT,
    version_id INTEGER NOT NULL,
    feature_id INTEGER NOT NULL,
    missing_count INTEGER NOT NULL DEFAULT 0,
    unique_count INTEGER NOT NULL DEFAULT 0,
    minimum REAL,
    maximum REAL,
    mean REAL,
    median REAL,
    std_dev REAL,
    outlier_count INTEGER NOT NULL DEFAULT 0,
    UNIQUE(version_id, feature_id),
    FOREIGN KEY(version_id) REFERENCES DataVersion(version_id) ON DELETE CASCADE,
    FOREIGN KEY(feature_id) REFERENCES Feature(feature_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS EDAResult (
    eda_result_id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id INTEGER NOT NULL,
    version_id INTEGER NOT NULL,
    feature_id INTEGER,
    target_feature_id INTEGER,
    analysis_type TEXT NOT NULL,
    chart_type TEXT,
    method_parameters TEXT,
    result_path TEXT,
    conclusion TEXT,
    FOREIGN KEY(task_id) REFERENCES Task(task_id) ON DELETE CASCADE,
    FOREIGN KEY(version_id) REFERENCES DataVersion(version_id),
    FOREIGN KEY(feature_id) REFERENCES Feature(feature_id),
    FOREIGN KEY(target_feature_id) REFERENCES Feature(feature_id)
);

CREATE TABLE IF NOT EXISTS PrepPipeline (
    pipeline_id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id INTEGER NOT NULL,
    input_version_id INTEGER NOT NULL,
    output_version_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    description TEXT,
    FOREIGN KEY(task_id) REFERENCES Task(task_id) ON DELETE CASCADE,
    FOREIGN KEY(input_version_id) REFERENCES DataVersion(version_id),
    FOREIGN KEY(output_version_id) REFERENCES DataVersion(version_id)
);

CREATE TABLE IF NOT EXISTS PrepStep (
    step_id INTEGER PRIMARY KEY AUTOINCREMENT,
    pipeline_id INTEGER NOT NULL,
    step_number INTEGER NOT NULL,
    operation_type TEXT NOT NULL,
    feature_id INTEGER,
    method TEXT NOT NULL,
    method_parameters TEXT,
    applied INTEGER NOT NULL DEFAULT 0 CHECK(applied IN (0,1)),
    result TEXT,
    UNIQUE(pipeline_id, step_number),
    FOREIGN KEY(pipeline_id) REFERENCES PrepPipeline(pipeline_id) ON DELETE CASCADE,
    FOREIGN KEY(feature_id) REFERENCES Feature(feature_id)
);

CREATE TABLE IF NOT EXISTS FactorAnalysis (
    factor_analysis_id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id INTEGER NOT NULL,
    feature_id INTEGER NOT NULL,
    dependency_type TEXT,
    association_strength REAL,
    p_value REAL,
    significance_level REAL,
    recommended INTEGER CHECK(recommended IN (0,1) OR recommended IS NULL),
    conclusion TEXT,
    FOREIGN KEY(task_id) REFERENCES Task(task_id) ON DELETE CASCADE,
    FOREIGN KEY(feature_id) REFERENCES Feature(feature_id)
);

CREATE TABLE IF NOT EXISTS Hypothesis (
    hypothesis_id INTEGER PRIMARY KEY AUTOINCREMENT,
    factor_analysis_id INTEGER NOT NULL,
    hypothesis_type TEXT,
    statement TEXT NOT NULL,
    test_method TEXT,
    null_hypothesis TEXT,
    alternative_hypothesis TEXT,
    test_statistic REAL,
    p_value REAL,
    significance_level REAL,
    decision TEXT,
    conclusion TEXT,
    FOREIGN KEY(factor_analysis_id) REFERENCES FactorAnalysis(factor_analysis_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS DataSplit (
    split_id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id INTEGER NOT NULL,
    version_id INTEGER NOT NULL,
    method TEXT NOT NULL,
    random_state INTEGER,
    shuffle INTEGER NOT NULL DEFAULT 1 CHECK(shuffle IN (0,1)),
    UNIQUE(task_id, split_id),
    FOREIGN KEY(task_id) REFERENCES Task(task_id) ON DELETE CASCADE,
    FOREIGN KEY(version_id) REFERENCES DataVersion(version_id)
);

CREATE TABLE IF NOT EXISTS Sample (
    sample_id INTEGER PRIMARY KEY AUTOINCREMENT,
    split_id INTEGER NOT NULL,
    sample_type TEXT NOT NULL CHECK(sample_type IN ('Обучающая', 'Валидационная', 'Тестовая')),
    share_percent REAL NOT NULL CHECK(share_percent > 0 AND share_percent <= 100),
    object_count INTEGER NOT NULL DEFAULT 0 CHECK(object_count >= 0),
    UNIQUE(split_id, sample_type),
    UNIQUE(split_id, sample_id),
    FOREIGN KEY(split_id) REFERENCES DataSplit(split_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS SampleMember (
    sample_id INTEGER NOT NULL,
    observation_id INTEGER NOT NULL,
    PRIMARY KEY(sample_id, observation_id),
    FOREIGN KEY(sample_id) REFERENCES Sample(sample_id) ON DELETE CASCADE,
    FOREIGN KEY(observation_id) REFERENCES Observation(observation_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_samplemember_observation ON SampleMember(observation_id);

CREATE TABLE IF NOT EXISTS RegressionModel (
    model_id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id INTEGER NOT NULL,
    split_id INTEGER NOT NULL,
    algorithm TEXT NOT NULL DEFAULT 'Множественная линейная регрессия',
    model_path TEXT,
    training_status TEXT NOT NULL DEFAULT 'Не обучена',
    UNIQUE(task_id, split_id),
    UNIQUE(model_id, split_id),
    FOREIGN KEY(task_id, split_id) REFERENCES DataSplit(task_id, split_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS ModelParameter (
    parameter_id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    value TEXT,
    value_type TEXT,
    UNIQUE(model_id, name),
    FOREIGN KEY(model_id) REFERENCES RegressionModel(model_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS ModelFactor (
    model_factor_id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id INTEGER NOT NULL,
    feature_id INTEGER NOT NULL,
    ordinal INTEGER NOT NULL,
    coefficient REAL,
    std_error REAL,
    t_stat REAL,
    p_value REAL,
    UNIQUE(model_id, feature_id),
    UNIQUE(model_id, ordinal),
    FOREIGN KEY(model_id) REFERENCES RegressionModel(model_id) ON DELETE CASCADE,
    FOREIGN KEY(feature_id) REFERENCES Feature(feature_id)
);

CREATE TABLE IF NOT EXISTS Prediction (
    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id INTEGER NOT NULL,
    sample_id INTEGER NOT NULL,
    observation_id INTEGER NOT NULL,
    actual_value REAL,
    predicted_value REAL,
    residual REAL,
    absolute_error REAL,
    FOREIGN KEY(model_id) REFERENCES RegressionModel(model_id) ON DELETE CASCADE,
    FOREIGN KEY(sample_id, observation_id) REFERENCES SampleMember(sample_id, observation_id) ON DELETE CASCADE,
    FOREIGN KEY(sample_id) REFERENCES Sample(sample_id),
    FOREIGN KEY(observation_id) REFERENCES Observation(observation_id)
);
CREATE INDEX IF NOT EXISTS idx_prediction_model_sample ON Prediction(model_id, sample_id);

CREATE TABLE IF NOT EXISTS EvaluationResult (
    evaluation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id INTEGER NOT NULL,
    sample_id INTEGER NOT NULL,
    metric_name TEXT NOT NULL,
    metric_value REAL NOT NULL,
    UNIQUE(model_id, sample_id, metric_name),
    FOREIGN KEY(model_id) REFERENCES RegressionModel(model_id) ON DELETE CASCADE,
    FOREIGN KEY(sample_id) REFERENCES Sample(sample_id)
);

CREATE TABLE IF NOT EXISTS BootstrapRun (
    bootstrap_id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id INTEGER NOT NULL,
    sample_id INTEGER NOT NULL,
    repetitions INTEGER NOT NULL CHECK(repetitions > 0),
    confidence_level REAL NOT NULL CHECK(confidence_level > 0 AND confidence_level < 1),
    interval_method TEXT NOT NULL,
    resampling_unit TEXT NOT NULL,
    random_state INTEGER,
    FOREIGN KEY(model_id) REFERENCES RegressionModel(model_id) ON DELETE CASCADE,
    FOREIGN KEY(sample_id) REFERENCES Sample(sample_id)
);

CREATE TABLE IF NOT EXISTS BootstrapCI (
    interval_id INTEGER PRIMARY KEY AUTOINCREMENT,
    bootstrap_id INTEGER NOT NULL,
    evaluation_id INTEGER,
    model_factor_id INTEGER,
    result_type TEXT NOT NULL CHECK(result_type IN ('Метрика', 'Коэффициент')),
    lower_bound REAL NOT NULL,
    upper_bound REAL NOT NULL,
    successful_repetitions INTEGER NOT NULL DEFAULT 0,
    CHECK ((evaluation_id IS NOT NULL AND model_factor_id IS NULL) OR
           (evaluation_id IS NULL AND model_factor_id IS NOT NULL)),
    FOREIGN KEY(bootstrap_id) REFERENCES BootstrapRun(bootstrap_id) ON DELETE CASCADE,
    FOREIGN KEY(evaluation_id) REFERENCES EvaluationResult(evaluation_id) ON DELETE CASCADE,
    FOREIGN KEY(model_factor_id) REFERENCES ModelFactor(model_factor_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS Interpretation (
    interpretation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id INTEGER NOT NULL,
    feature_id INTEGER,
    interpretation_type TEXT NOT NULL,
    text TEXT NOT NULL,
    practical_conclusion TEXT,
    recommendation TEXT,
    FOREIGN KEY(model_id) REFERENCES RegressionModel(model_id) ON DELETE CASCADE,
    FOREIGN KEY(feature_id) REFERENCES Feature(feature_id)
);

-- Дополнительная целостность, которую нельзя выразить простыми внешними ключами.
CREATE TRIGGER IF NOT EXISTS trg_feature_stats_same_dataset_insert
BEFORE INSERT ON FeatureStats
BEGIN
    SELECT CASE WHEN (SELECT dataset_id FROM DataVersion WHERE version_id=NEW.version_id)
        != (SELECT dataset_id FROM Feature WHERE feature_id=NEW.feature_id)
        THEN RAISE(ABORT, 'Признак и версия данных должны относиться к одному датасету') END;
END;

CREATE TRIGGER IF NOT EXISTS trg_split_same_dataset_insert
BEFORE INSERT ON DataSplit
BEGIN
    SELECT CASE WHEN (SELECT dataset_id FROM Task WHERE task_id=NEW.task_id)
        != (SELECT dataset_id FROM DataVersion WHERE version_id=NEW.version_id)
        THEN RAISE(ABORT, 'Задача и версия данных должны относиться к одному датасету') END;
END;

CREATE TRIGGER IF NOT EXISTS trg_samplemember_same_version_insert
BEFORE INSERT ON SampleMember
BEGIN
    SELECT CASE WHEN (SELECT version_id FROM Observation WHERE observation_id=NEW.observation_id)
        != (SELECT ds.version_id FROM Sample s JOIN DataSplit ds ON ds.split_id=s.split_id WHERE s.sample_id=NEW.sample_id)
        THEN RAISE(ABORT, 'Объект должен принадлежать версии данных выбранного разбиения') END;
END;

CREATE TRIGGER IF NOT EXISTS trg_prediction_same_split_insert
BEFORE INSERT ON Prediction
BEGIN
    SELECT CASE WHEN (SELECT split_id FROM RegressionModel WHERE model_id=NEW.model_id)
        != (SELECT split_id FROM Sample WHERE sample_id=NEW.sample_id)
        THEN RAISE(ABORT, 'Модель и выборка должны относиться к одному разбиению') END;
END;

CREATE TRIGGER IF NOT EXISTS trg_evaluation_same_split_insert
BEFORE INSERT ON EvaluationResult
BEGIN
    SELECT CASE WHEN (SELECT split_id FROM RegressionModel WHERE model_id=NEW.model_id)
        != (SELECT split_id FROM Sample WHERE sample_id=NEW.sample_id)
        THEN RAISE(ABORT, 'Модель и выборка должны относиться к одному разбиению') END;
END;

CREATE TRIGGER IF NOT EXISTS trg_bootstrap_same_split_insert
BEFORE INSERT ON BootstrapRun
BEGIN
    SELECT CASE WHEN (SELECT split_id FROM RegressionModel WHERE model_id=NEW.model_id)
        != (SELECT split_id FROM Sample WHERE sample_id=NEW.sample_id)
        THEN RAISE(ABORT, 'Bootstrap и выборка должны относиться к одному разбиению модели') END;
END;

CREATE TRIGGER IF NOT EXISTS trg_eda_same_dataset_insert
BEFORE INSERT ON EDAResult
BEGIN
    SELECT CASE WHEN (SELECT dataset_id FROM Task WHERE task_id=NEW.task_id)
        != (SELECT dataset_id FROM DataVersion WHERE version_id=NEW.version_id)
        THEN RAISE(ABORT, 'Задача и версия ИАД должны относиться к одному датасету') END;
    SELECT CASE WHEN NEW.feature_id IS NOT NULL AND
        (SELECT dataset_id FROM Feature WHERE feature_id=NEW.feature_id)
        != (SELECT dataset_id FROM Task WHERE task_id=NEW.task_id)
        THEN RAISE(ABORT, 'Анализируемый признак должен относиться к датасету задачи') END;
    SELECT CASE WHEN NEW.target_feature_id IS NOT NULL AND
        (SELECT dataset_id FROM Feature WHERE feature_id=NEW.target_feature_id)
        != (SELECT dataset_id FROM Task WHERE task_id=NEW.task_id)
        THEN RAISE(ABORT, 'Целевой признак должен относиться к датасету задачи') END;
END;

CREATE TRIGGER IF NOT EXISTS trg_prep_pipeline_same_dataset_insert
BEFORE INSERT ON PrepPipeline
BEGIN
    SELECT CASE WHEN (SELECT dataset_id FROM Task WHERE task_id=NEW.task_id)
        != (SELECT dataset_id FROM DataVersion WHERE version_id=NEW.input_version_id)
        OR (SELECT dataset_id FROM Task WHERE task_id=NEW.task_id)
        != (SELECT dataset_id FROM DataVersion WHERE version_id=NEW.output_version_id)
        THEN RAISE(ABORT, 'Задача и версии подготовки должны относиться к одному датасету') END;
END;

CREATE TRIGGER IF NOT EXISTS trg_prep_step_feature_same_dataset_insert
BEFORE INSERT ON PrepStep
WHEN NEW.feature_id IS NOT NULL
BEGIN
    SELECT CASE WHEN (SELECT dataset_id FROM Feature WHERE feature_id=NEW.feature_id)
        != (SELECT t.dataset_id FROM PrepPipeline p JOIN Task t ON t.task_id=p.task_id WHERE p.pipeline_id=NEW.pipeline_id)
        THEN RAISE(ABORT, 'Признак шага подготовки должен относиться к датасету задачи') END;
END;

CREATE TRIGGER IF NOT EXISTS trg_factor_analysis_same_dataset_insert
BEFORE INSERT ON FactorAnalysis
BEGIN
    SELECT CASE WHEN (SELECT dataset_id FROM Task WHERE task_id=NEW.task_id)
        != (SELECT dataset_id FROM Feature WHERE feature_id=NEW.feature_id)
        THEN RAISE(ABORT, 'Анализируемый фактор должен относиться к датасету задачи') END;
END;

CREATE TRIGGER IF NOT EXISTS trg_model_factor_same_dataset_insert
BEFORE INSERT ON ModelFactor
BEGIN
    SELECT CASE WHEN (SELECT dataset_id FROM Feature WHERE feature_id=NEW.feature_id)
        != (SELECT t.dataset_id FROM RegressionModel m JOIN Task t ON t.task_id=m.task_id WHERE m.model_id=NEW.model_id)
        THEN RAISE(ABORT, 'Фактор модели должен относиться к датасету задачи') END;
END;

CREATE TRIGGER IF NOT EXISTS trg_interpretation_same_dataset_insert
BEFORE INSERT ON Interpretation
WHEN NEW.feature_id IS NOT NULL
BEGIN
    SELECT CASE WHEN (SELECT dataset_id FROM Feature WHERE feature_id=NEW.feature_id)
        != (SELECT t.dataset_id FROM RegressionModel m JOIN Task t ON t.task_id=m.task_id WHERE m.model_id=NEW.model_id)
        THEN RAISE(ABORT, 'Признак интерпретации должен относиться к датасету задачи') END;
END;

CREATE TRIGGER IF NOT EXISTS trg_samplemember_no_overlap_insert
BEFORE INSERT ON SampleMember
BEGIN
    SELECT CASE WHEN EXISTS (
        SELECT 1
        FROM SampleMember sm
        JOIN Sample existing_sample ON existing_sample.sample_id=sm.sample_id
        JOIN Sample new_sample ON new_sample.sample_id=NEW.sample_id
        WHERE sm.observation_id=NEW.observation_id
          AND existing_sample.split_id=new_sample.split_id
          AND sm.sample_id<>NEW.sample_id
    ) THEN RAISE(ABORT, 'Один объект не может входить в разные выборки одного разбиения') END;
END;

CREATE TRIGGER IF NOT EXISTS trg_bootstrap_ci_same_result_insert
BEFORE INSERT ON BootstrapCI
BEGIN
    SELECT CASE WHEN NEW.evaluation_id IS NOT NULL AND (
        (SELECT model_id FROM EvaluationResult WHERE evaluation_id=NEW.evaluation_id)
            != (SELECT model_id FROM BootstrapRun WHERE bootstrap_id=NEW.bootstrap_id)
        OR (SELECT sample_id FROM EvaluationResult WHERE evaluation_id=NEW.evaluation_id)
            != (SELECT sample_id FROM BootstrapRun WHERE bootstrap_id=NEW.bootstrap_id)
        OR NEW.result_type <> 'Метрика'
    ) THEN RAISE(ABORT, 'Интервал метрики должен относиться к оценке этой модели и выборки') END;
    SELECT CASE WHEN NEW.model_factor_id IS NOT NULL AND (
        (SELECT model_id FROM ModelFactor WHERE model_factor_id=NEW.model_factor_id)
            != (SELECT model_id FROM BootstrapRun WHERE bootstrap_id=NEW.bootstrap_id)
        OR NEW.result_type <> 'Коэффициент'
    ) THEN RAISE(ABORT, 'Интервал коэффициента должен относиться к этой модели') END;
END;
