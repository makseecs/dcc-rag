import React, { useEffect, useState, useCallback } from "react";
import { Modal, Upload, Button, Radio, Space, message, Typography } from "antd";
import { UploadOutlined, FileOutlined } from "@ant-design/icons";
import styled from "styled-components";

const { Text } = Typography;

// Styled components for better UI
const DropZone = styled.div`
  border: 2px dashed ${({ isDragging }) => (isDragging ? "#1890ff" : "#d9d9d9")};
  border-radius: 8px;
  padding: 24px;
  text-align: center;
  background: ${({ isDragging, hasFile }) =>
    isDragging ? "#e6f7ff" : hasFile ? "#e6f0fa" : "#fafafa"};
  transition: all 0.3s ease;
  cursor: pointer;
  min-height: 120px;
  display: flex;
  flex-direction: column;
  justify-content: center;
  align-items: center;

  &:hover {
    border-color: #40a9ff;
    background: #f0f5ff;
  }
`;

const DocumentTypeSection = styled.div`
  margin-top: 24px;
`;

const UploadModal = ({ visible, onClose, onUpload, selectedFile, selectedLangauge }) => {
  const [file, setFile] = useState(null);
  const [docType, setDocType] = useState("default");
  const [language, setLanguage] = useState("english");
  const [isDragging, setIsDragging] = useState(false);

  // Document type options
  const docTypes = [
    { value: "default", label: "General" },
    { value: "law_book", label: "Law Book" },
    { value: "research_paper", label: "Research Paper" },
    { value: "medical_book", label: "Medical Book" },
    { value: "bank_statement", label: "Bank Statement" },
    { value: "financial_sheet", label: "Financial Sheet" },
    { value: "brochure", label: "Brochure" },
    { value: "pamphlet", label: "Pamphlet" },
    { value: "banner", label: "Banner" },
  ];
  const languages = [
    { value: "english", label: "English" },
    { value: "arabic", label: "Arabic" },
    { value: "french", label: "French" },
    { value: "german", label: "German" },
    { value: "spanish", label: "Spanish" },
    { value: "italian", label: "Italian" },
    { value: "portuguese", label: "Portuguese" },
    { value: "chinese", label: "Chinese" },
    ]
  // Supported MIME types and extensions
  const supportedTypes = {
    "application/pdf": ".pdf",
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/tiff": ".tiff",
    "image/bmp": ".bmp",
    "application/msword": ".doc",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "text/csv": ".csv",
    "application/vnd.ms-excel": ".xls",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
  };

  useEffect(() => {
    setFile(selectedFile || null);
  }, [selectedFile]);
  useEffect(() => {
    setLanguage(selectedLangauge || null);
  }, [selectedLangauge]);

  // Memoized handlers for performance
  const handleDragOver = useCallback((e) => {
    e.preventDefault();
    setIsDragging(true);
  }, []);

  const handleDragLeave = useCallback((e) => {
    e.preventDefault();
    setIsDragging(false);
  }, []);

  const handleDrop = useCallback((e) => {
    e.preventDefault();
    setIsDragging(false);
    const droppedFile = e.dataTransfer.files[0];
    if (droppedFile && supportedTypes[droppedFile.type]) {
      setFile(droppedFile);
    } else {
      message.error("Please upload a valid file (PDF, image, DOC, DOCX, CSV, XLSX)");
    }
  }, []);

  const handleUpload = useCallback((uploadedFile) => {
    if (!supportedTypes[uploadedFile.type]) {
      message.error("Only PDF, image, DOC, DOCX, CSV, and XLSX files are supported");
      return false;
    }
    setFile(uploadedFile);
    setLanguage(language);
    return false; // Prevent default upload behavior
  }, []);

  const handleSubmit = useCallback(async () => {
    if (!file) {
      message.warning("Please select a file to upload");
      return;
    }
    try {
      await onUpload(file, docType, language);
      message.success("File uploaded successfully");
      resetModal();
    } catch (error) {
      message.error("Upload failed. Please try again.");
    }
  }, [file, docType, onUpload, language]);

  const resetModal = useCallback(() => {
    setFile(null);
    setDocType("default");
    setLanguage("english");
    setIsDragging(false);
    onClose();
  }, [onClose]);

  return (
    <Modal
      title="Upload Document"
      open={visible}
      onCancel={resetModal}
      footer={[
        <Button key="cancel" onClick={resetModal}>
          Cancel
        </Button>,
        <Button
          key="submit"
          type="primary"
          onClick={handleSubmit}
          loading={false} // Add loading state if needed
        >
          Upload
        </Button>,
      ]}
      width={520}
      centered
      bodyStyle={{ padding: "24px" }}
    >
      <DropZone
        isDragging={isDragging}
        hasFile={!!file}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={() => document.querySelector(".ant-upload input").click()}
        role="region"
        aria-label="File upload drop zone"
      >
        {file ? (
          <Space direction="vertical" size={8}>
            <FileOutlined style={{ fontSize: "24px", color: "#1890ff" }} />
            <Text>{file.name}</Text>
          </Space>
        ) : (
          <Space direction="vertical" size={8}>
            <UploadOutlined style={{ fontSize: "24px", color: "#8c8c8c" }} />
            <Text type="secondary">
              Drag and drop a file here or click to select (PDF, image, DOC, DOCX, CSV, XLSX)
            </Text>
          </Space>
        )}
        <Upload
          accept=".pdf,.png,.jpg,.jpeg,.tiff,.bmp,.doc,.docx,.csv,.xls,.xlsx"
          beforeUpload={handleUpload}
          showUploadList={false}
          style={{ display: "none" }} // Hidden but triggered by DropZone click
        >
          <Button style={{ display: "none" }}>Select File</Button>
        </Upload>
      </DropZone>

      <DocumentTypeSection>
        <Text strong style={{ display: "block", marginBottom: "12px" }}>
          Document Language
        </Text>
        <Radio.Group
          value={language}
          onChange={(e) => setLanguage(e.target.value)}
          style={{ width: "100%" }}
        >
          <Space direction="vertical" size={8}>
            {languages.map(({ value, label }) => (
              <Radio key={value} value={value}>
                {label}
              </Radio>
            ))}
          </Space>
        </Radio.Group>
      </DocumentTypeSection>
      <DocumentTypeSection>
        <Text strong style={{ display: "block", marginBottom: "12px" }}>
          Document Type
        </Text>
        <Radio.Group
          value={docType}
          onChange={(e) => setDocType(e.target.value)}
          style={{ width: "100%" }}
        >
          <Space direction="vertical" size={8}>
            {docTypes.map(({ value, label }) => (
              <Radio key={value} value={value}>
                {label}
              </Radio>
            ))}
          </Space>
        </Radio.Group>
      </DocumentTypeSection>
    </Modal>
  );
};

export default UploadModal;