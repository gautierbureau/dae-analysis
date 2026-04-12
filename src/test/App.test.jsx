import { describe, it, expect, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import App from '../App.jsx'

// Mock heavy page components so tests stay fast and avoid jsdom limitations
vi.mock('../pages/LinearSystem.jsx', () => ({
  default: () => <div data-testid="linear-system-page">Linear System Page</div>,
}))
vi.mock('../pages/NonlinearSystem.jsx', () => ({
  default: () => <div data-testid="nonlinear-system-page">Nonlinear System Page</div>,
}))
vi.mock('../pages/PowerSystems.jsx', () => ({
  default: () => <div data-testid="power-systems-page">Power Systems Page</div>,
}))

describe('App', () => {
  it('renders the home page by default', () => {
    render(<App />)
    expect(screen.getByText('DAE Analysis Suite')).toBeInTheDocument()
  })

  it('does not show the navbar on the home page', () => {
    render(<App />)
    expect(screen.queryByText('← Home')).not.toBeInTheDocument()
  })

  it('navigates to the Linear DAE page when its card is clicked', async () => {
    const user = userEvent.setup()
    render(<App />)

    await user.click(screen.getByText('Interactive Linear Analysis'))

    expect(screen.getByTestId('linear-system-page')).toBeInTheDocument()
    // The home hero heading should no longer be visible
    expect(screen.queryByRole('heading', { name: /DAE Analysis Suite/i })).not.toBeInTheDocument()
  })

  it('navigates to the Nonlinear DAE page when its card is clicked', async () => {
    const user = userEvent.setup()
    render(<App />)

    await user.click(screen.getByText('Interactive Nonlinear Analysis'))

    expect(screen.getByTestId('nonlinear-system-page')).toBeInTheDocument()
  })

  it('navigates to the Reference page when its card is clicked', async () => {
    const user = userEvent.setup()
    render(<App />)

    await user.click(screen.getByText('Static Reference'))

    expect(screen.getByTitle('Static Reference')).toBeInTheDocument()
  })

  it('shows the navbar when not on the home page', async () => {
    const user = userEvent.setup()
    render(<App />)

    await user.click(screen.getByText('Interactive Linear Analysis'))

    expect(screen.getByText('← Home')).toBeInTheDocument()
  })

  it('returns to the home page when the Home navbar button is clicked', async () => {
    const user = userEvent.setup()
    render(<App />)

    await user.click(screen.getByText('Interactive Linear Analysis'))
    await user.click(screen.getByText('← Home'))

    expect(screen.getByText('DAE Analysis Suite')).toBeInTheDocument()
    expect(screen.queryByText('← Home')).not.toBeInTheDocument()
  })

  it('can switch between pages using the navbar tabs', async () => {
    const user = userEvent.setup()
    render(<App />)

    // Go to linear page
    await user.click(screen.getByText('Interactive Linear Analysis'))
    expect(screen.getByTestId('linear-system-page')).toBeInTheDocument()

    // Switch to nonlinear via navbar
    await user.click(screen.getByRole('button', { name: '◐ Nonlinear DAE' }))
    expect(screen.getByTestId('nonlinear-system-page')).toBeInTheDocument()
  })
})

describe('HomePage', () => {
  it('renders the three tool cards', () => {
    render(<App />)

    expect(screen.getByText('Static Reference')).toBeInTheDocument()
    expect(screen.getByText('Interactive Linear Analysis')).toBeInTheDocument()
    expect(screen.getByText('Interactive Nonlinear Analysis')).toBeInTheDocument()
  })

  it('displays the equation pills in the hero section', () => {
    render(<App />)

    expect(screen.getByText('M·ṡ = F(s,α,u)')).toBeInTheDocument()
    expect(screen.getByText('0 = G(s,α,u)')).toBeInTheDocument()
    expect(screen.getByText('y = H(s,α,u)')).toBeInTheDocument()
  })

  it('shows the correct subtitles for each card', () => {
    render(<App />)

    expect(screen.getByText('Model3Diff2Alg')).toBeInTheDocument()
    expect(screen.getByText('Model3Diff2Alg · 6 parameters')).toBeInTheDocument()
    expect(screen.getByText('Van der Pol / Stuart-Landau · μ parameter')).toBeInTheDocument()
  })

  it('renders the footer', () => {
    render(<App />)

    expect(screen.getByText(/DAE Analysis Suite · Model3Diff2Alg/)).toBeInTheDocument()
  })
})

describe('NavBar', () => {
  it('shows the active page label in the navbar after navigating', async () => {
    const user = userEvent.setup()
    render(<App />)

    await user.click(screen.getByText('Interactive Linear Analysis'))

    // The linear tab button should be present and visible in the navbar
    const linearTab = screen.getByRole('button', { name: 'Σ Linear DAE' })
    expect(linearTab).toBeInTheDocument()
  })

  it('renders all four page tabs in the navbar', async () => {
    const user = userEvent.setup()
    render(<App />)

    await user.click(screen.getByText('Interactive Linear Analysis'))

    expect(screen.getByRole('button', { name: '§ Static Reference' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Σ Linear DAE' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: '◐ Nonlinear DAE' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'φ Power Systems' })).toBeInTheDocument()
  })
})

describe('PowerSystems navigation', () => {
  it('navigates to Power Systems page when its card is clicked', async () => {
    const user = userEvent.setup()
    render(<App />)

    await user.click(screen.getByText('Power Systems Tutorial'))

    expect(screen.getByTestId('power-systems-page')).toBeInTheDocument()
  })

  it('shows navbar after navigating to Power Systems page', async () => {
    const user = userEvent.setup()
    render(<App />)

    await user.click(screen.getByText('Power Systems Tutorial'))

    expect(screen.getByText('← Home')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'φ Power Systems' })).toBeInTheDocument()
  })

  it('can switch to Power Systems from another page via navbar', async () => {
    const user = userEvent.setup()
    render(<App />)

    await user.click(screen.getByText('Interactive Linear Analysis'))
    await user.click(screen.getByRole('button', { name: 'φ Power Systems' }))

    expect(screen.getByTestId('power-systems-page')).toBeInTheDocument()
  })
})
