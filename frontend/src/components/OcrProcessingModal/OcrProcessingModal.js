// OCRProcessingModal.jsx
import React, { useEffect, useState } from 'react';
import { Modal } from 'antd';
import { LoadingOutlined } from '@ant-design/icons';
import styled, { keyframes } from 'styled-components';

// Animation keyframes (only for text now)
const pulseAnimation = keyframes`
  0% { opacity: 0.6; }
  50% { opacity: 1; }
  100% { opacity: 0.6; }
`;

// Styled components
const ModalWrapper = styled(Modal)`
  .ant-modal-content {
    background: rgba(0, 0, 0, 0.7);
    backdrop-filter: blur(8px);
    border-radius: 12px;
    box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
    border: 1px solid rgba(255, 255, 255, 0.1);
  }

  .ant-modal-body {
    padding: 40px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
  }
`;

const GIFContainer = styled.div`
  width: 200px;
  height: 200px;
  overflow: hidden;
`;

const ProcessingGIF = styled.img`
  width: 100%;
  height: 100%;
  object-fit: cover;
`;

const ProcessingText = styled.div`
  margin-top: 24px;
  font-size: 18px;
  color: #fff;
  font-weight: 500;
  animation: ${pulseAnimation} 2s infinite;
  text-align: center;
`;

const LoadingIcon = styled(LoadingOutlined)`
  font-size: 32px;
  color: #1890ff;
  margin-bottom: 16px;
`;

const processingMessages = [
  'Scanning document structure...',
  'Extracting text patterns...',
  'Analyzing character formations...',
  'Processing visual elements...',
  'Converting to readable text...',
  'Optimizing recognition accuracy...',
];

export const OCRProcessingModal = ({ visible, onCancel }) => {
  const [currentMessage, setCurrentMessage] = useState('');

  useEffect(() => {
    if (visible) {
      // Change message every 2 seconds
      const interval = setInterval(() => {
        const randomIndex = Math.floor(Math.random() * processingMessages.length);
        setCurrentMessage(processingMessages[randomIndex]);
      }, 2000);

      // Set initial message
      setCurrentMessage(processingMessages[0]);

      return () => clearInterval(interval);
    }
  }, [visible]);

  return (
    <ModalWrapper
      visible={visible}
      onCancel={onCancel}
      footer={null}
      closable={false}
      maskStyle={{
        background: 'transparent',
        backdropFilter: 'blur(8px)',
      }}
      width={400}
      centered
    >
      <LoadingIcon />
      <GIFContainer>
        <ProcessingGIF src="/images/scan.gif" alt="OCR Processing" />
      </GIFContainer>
      <ProcessingText>{currentMessage}</ProcessingText>
    </ModalWrapper>
  );
};

// Usage example
const App = () => {
  const [isModalVisible, setIsModalVisible] = useState(false);

  return (
    <>
      <button onClick={() => setIsModalVisible(true)}>Start OCR</button>
      <OCRProcessingModal
        visible={isModalVisible}
        onCancel={() => setIsModalVisible(false)}
      />
    </>
  );
};

export default App;