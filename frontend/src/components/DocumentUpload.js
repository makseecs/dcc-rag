import React, { useState } from 'react';
import { Upload, Radio, Button, message, Spin } from 'antd'; // Import Spin for loading indicator
import { UploadOutlined } from '@ant-design/icons';
import { api } from '../services/api';

function DocumentUpload({ selectedSession }) {
  const [option, setOption] = useState('Primary (Chat-Specific)');
  const [loading, setLoading] = useState(false); // State to manage loading

  const uploadProps = {
    beforeUpload: async (file) => {
      console.log('Upload clicked with file:', file);
      setLoading(true); // Start loading when upload begins

      if (option === 'Primary (Chat-Specific)' && file.name.endsWith('.csv')) {
        message.error("CSV is only allowed for 'Cache' option.");
        setLoading(false); // Stop loading in case of validation error
        return Upload.LIST_IGNORE;
      }

      const formData = new FormData();
      formData.append('file', file);
      formData.append('option', option);

      if (option === 'Primary (Chat-Specific)' && !selectedSession) {
        message.error("Please select a chat session for Chat-Specific uploads.");
        setLoading(false); // Stop loading in case of validation error
        return Upload.LIST_IGNORE;
      }

      if (option === 'Primary (Chat-Specific)' && selectedSession) {
        formData.append('session_id', selectedSession);
      }

      console.log('FormData being sent:', Object.fromEntries(formData)); // Debug log

      try {
        const response = await api.uploadDocument(formData);
        message.success(response.data.message);
      } catch (e) {
        if (e.response && e.response.data) {
          message.error(`Upload failed: ${e.response.data.detail || e.message}`);
        } else {
          message.error("Upload failed: " + e.message);
        }
      } finally {
        setLoading(false); // Stop loading regardless of success or failure
      }

      return Upload.LIST_IGNORE;
    },
    accept: '.pdf, .csv',
    showUploadList: false,
  };

  return (
    <div className="document-upload">
      <Radio.Group 
        value={option} 
        onChange={(e) => setOption(e.target.value)}
        style={{ display: 'flex', flexDirection: 'column', gap: '8px' }} // Add styling for better layout
      >
        <Radio value="Primary (Chat-Specific)">Chat-Specific</Radio>
        <Radio value="Cache (Shared)">Cache</Radio>
        <Radio value="Shared Knowledge">Shared Knowledge</Radio>
      </Radio.Group>

      {/* Show loader while uploading */}
      <Spin spinning={loading} tip="Uploading..." size="large" style={{ marginTop: 16 }}>
        <Upload {...uploadProps}>
          <Button 
            type="primary" 
            icon={<UploadOutlined />} 
            size="large" 
            style={{ marginTop: 16, width: '100%' }}
            disabled={loading} // Disable button while loading
          >
            Upload Document
          </Button>
        </Upload>
      </Spin>
    </div>
  );
}

export default DocumentUpload;