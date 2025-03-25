import React, { useEffect, useState } from "react";
import { Modal, Upload, Button, Radio, Space, message } from "antd";

const UploadModal = ({ visible, onClose, onUpload, selectedFile }) => {
  const [draggedFile, setDraggedFile] = useState(null);
  const [selectedDocType, setSelectedDocType] = useState("General");
  const [isDragging, setIsDragging] = useState(false);

  useEffect(() => {
    if (selectedFile) {
      setDraggedFile(selectedFile);
    }
  }, [selectedFile]);

  const handleUploadSubmit = async () => {
    if (!draggedFile) {
      message.warning("Please select a file first");
      return;
    }
    await onUpload(draggedFile, selectedDocType);
    handleClose();
  };

  const handleClose = () => {
    setDraggedFile(null);
    setSelectedDocType("General");
    onClose();
  };

  return (
    <Modal
      title="Upload Document"
      open={visible}
      onCancel={handleClose}
      footer={[
        <Button key="cancel" onClick={handleClose}>
          Cancel
        </Button>,
        <Button key="submit" type="primary" onClick={handleUploadSubmit}>
          Upload
        </Button>,
      ]}
    >
      <div
        style={{
          border: `2px dashed ${isDragging ? "#1890ff" : "#d9d9d9"}`,
          borderRadius: "8px",
          padding: "20px",
          textAlign: "center",
          background: isDragging
            ? "#e6f7ff"
            : draggedFile
            ? "rgb(225 240 252)"
            : "#fafafa",
          marginBottom: "20px",
          transition: "all 0.3s",
        }}
        onDragOver={(e) => {
          e.preventDefault();
          e.stopPropagation();
          setIsDragging(true);
        }}
        onDragLeave={(e) => {
          e.preventDefault();
          e.stopPropagation();
          setIsDragging(false);
        }}
        onDrop={(e) => {
          e.preventDefault();
          e.stopPropagation();
          setIsDragging(false);
          const files = e.dataTransfer.files;
          if (files && files.length > 0) {
            setDraggedFile(files[0]);
          }
        }}
      >
        {draggedFile ? (
          <p>File selected: {draggedFile.name}</p>
        ) : (
          <p>Drag and drop your file here, or click to select</p>
        )}
        <Upload
          beforeUpload={(file) => {
            setDraggedFile(file);
            return false;
          }}
          showUploadList={false}
        >
          <Button>Select File</Button>
        </Upload>
      </div>

      <div style={{ marginTop: "20px" }}>
        <p style={{ marginBottom: "8px" }}>Document Type:</p>
        <Radio.Group
          value={selectedDocType}
          onChange={(e) => setSelectedDocType(e.target.value)}
        >
          <Space direction="vertical">
            <Radio value="law">Law</Radio>
            <Radio value="general">General</Radio>
            <Radio value="research">Research Paper</Radio>
          </Space>
        </Radio.Group>
      </div>
    </Modal>
  );
};

export default UploadModal;
