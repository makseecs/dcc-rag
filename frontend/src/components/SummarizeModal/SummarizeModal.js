import React, { useState } from "react";
import { Modal, Select, Radio, Button, Space, message } from "antd";

const SummarizeModal = ({ visible, onClose, documents, onSubmit }) => {
  const [selectedDocument, setSelectedDocument] = useState(null);
  const [summaryType, setSummaryType] = useState("");
  const [messageApi, contextHolder] = message.useMessage();

  const handleSubmit = () => {
    if (!selectedDocument) {
      messageApi.warning("Please select a document");
      return;
    }
    onSubmit({ documentId: selectedDocument, summaryType });
    setSelectedDocument(null);
    setSummaryType("");
  };

  return (
    <Modal
      title="Summarize Document"
      open={visible}
      onCancel={onClose}
      footer={null}
    >
      {contextHolder}
      <Space direction="vertical" style={{ width: "100%" }} size="large">
        <div>
          <h4>Select Document</h4>
          <Select
            style={{ width: "100%" }}
            placeholder="Choose a document"
            onChange={setSelectedDocument}
            value={selectedDocument}
          >
            {documents.map((doc) => (
              <Select.Option key={doc.kb_id} value={doc.kb_id}>
                {doc.name}
              </Select.Option>
            ))}
          </Select>
        </div>

        <div>
          <h4>Summary Type</h4>
          <Radio.Group
            onChange={(e) => setSummaryType(e.target.value)}
            value={summaryType}
          >
            <Space direction="vertical">
              <Radio value="detailed summary">Detailed Summary</Radio>
              <Radio value="general overview">General Overview</Radio>
              <Radio value="main keypoints">Main keypoints</Radio>
            </Space>
          </Radio.Group>
        </div>

        <Button type="primary" block onClick={handleSubmit}>
          Generate Summary
        </Button>
      </Space>
    </Modal>
  );
};

export default SummarizeModal;
